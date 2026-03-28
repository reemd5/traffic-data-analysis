#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <cassert>

#include <cuda.h>
#include <cuda_runtime.h>

#define MAX_RECORDS 20000000
#define MAX_LINE_LENGTH 256
#define HOURS 24
#define DAYS 7
#define MONTHS 12
#define YEARS 10
#define COMPLEXITY_MULTIPLIER 50

#define BLOCK_SIZE 256

typedef struct {
    char date_time[64];
    int holiday;
    float temp;
    float rain_1h;
    float snow_1h;
    int clouds_all;
    int traffic_volume;
    int hour;
    int day_of_week;
    int month;
    int year;
    int is_weekend;
    int is_congested;
    float temp_normalized;
    float traffic_normalized;
} TrafficRecord;

typedef struct {
    int count;

    int *d_holiday;
    float *d_temp;
    float *d_rain_1h;
    float *d_snow_1h;
    int *d_clouds_all;
    int *d_traffic_volume;
    int *d_hour;
    int *d_day_of_week;
    int *d_month;
    int *d_year;
    int *d_is_weekend;
    int *d_is_congested;
    float *d_temp_normalized;
    float *d_traffic_normalized;
} TrafficDatasetGPU;


// CSV loader (host)
// Host function: reads CSV file and parses into host memory structs
TrafficRecord *load_massive_dataset_host(const char *filename, int &out_count) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        printf("Error: Cannot open massive dataset!\nPlease run the dataset generator first!\n");
        out_count = 0;
        return NULL;
    }

    TrafficRecord *records = (TrafficRecord *)malloc(MAX_RECORDS * sizeof(TrafficRecord));
    if (!records) {
        fprintf(stderr, "Failed to allocate host records\n");
        fclose(file);
        out_count = 0;
        return NULL;
    }

    char line[MAX_LINE_LENGTH];
    if (!fgets(line, sizeof(line), file)) {
        fprintf(stderr, "Empty file or header read error\n");
        fclose(file);
        free(records);
        out_count = 0;
        return NULL;
    }

    int count = 0;
    int progress_interval = MAX_RECORDS / 100;
    while (fgets(line, sizeof(line), file) && count < MAX_RECORDS) {
        TrafficRecord &rec = records[count];
        memset(&rec, 0, sizeof(TrafficRecord));
        char *token = strtok(line, ",");
        if (token) strncpy(rec.date_time, token, sizeof(rec.date_time) - 1);
        token = strtok(NULL, ",");
        rec.holiday = token && strcmp(token, "None") != 0;
        token = strtok(NULL, ",");
        rec.temp = token ? atof(token) : 0.0f;
        token = strtok(NULL, ",");
        rec.rain_1h = token ? atof(token) : 0.0f;
        token = strtok(NULL, ",");
        rec.snow_1h = token ? atof(token) : 0.0f;
        token = strtok(NULL, ",");
        rec.clouds_all = token ? atoi(token) : 0;
        strtok(NULL, ",");
        strtok(NULL, ",");
        token = strtok(NULL, "\n");
        rec.traffic_volume = token ? atoi(token) : 0;

        int y, m, d, h, min, sec;
        if (sscanf(rec.date_time, "%d-%d-%d %d:%d:%d", &y, &m, &d, &h, &min, &sec) == 6) {
            rec.year = y;
            rec.month = m;
            rec.hour = h;
            rec.day_of_week = (d + m + y) % 7;
            rec.is_weekend = (rec.day_of_week == 0 || rec.day_of_week == 6) ? 1 : 0;
        } else {
            rec.year = 2012;
            rec.month = 1;
            rec.hour = 0;
            rec.day_of_week = 0;
            rec.is_weekend = 0;
        }

        count++;
        if (count % progress_interval == 0) {
            printf("Loading: %d%% (%d records)\n", (count * 100) / MAX_RECORDS, count);
            fflush(stdout);
        }
    }

    fclose(file);
    printf("\nLoaded %d million records\n", count / 1000000);
    out_count = count;
    return records;
}

// Copy host -> device and cleanup
// Host function: allocates device memory and copies each host array to GPU
TrafficDatasetGPU allocate_and_copy_to_device(TrafficRecord *h_records, int count) {
    TrafficDatasetGPU ds;
    ds.count = count;
    size_t n = (size_t)count;

    int *h_holiday = (int*)malloc(n * sizeof(int));
    float *h_temp = (float*)malloc(n * sizeof(float));
    float *h_rain = (float*)malloc(n * sizeof(float));
    float *h_snow = (float*)malloc(n * sizeof(float));
    int *h_clouds = (int*)malloc(n * sizeof(int));
    int *h_traffic = (int*)malloc(n * sizeof(int));
    int *h_hour = (int*)malloc(n * sizeof(int));
    int *h_day = (int*)malloc(n * sizeof(int));
    int *h_month = (int*)malloc(n * sizeof(int));
    int *h_year = (int*)malloc(n * sizeof(int));
    int *h_is_weekend = (int*)malloc(n * sizeof(int));
    int *h_is_congested = (int*)malloc(n * sizeof(int));
    float *h_temp_norm = (float*)malloc(n * sizeof(float));
    float *h_traffic_norm = (float*)malloc(n * sizeof(float));

    if (!h_holiday || !h_temp) {
        fprintf(stderr, "Host temporary allocation failed\n");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < count; ++i) {
        h_holiday[i] = h_records[i].holiday;
        h_temp[i] = h_records[i].temp;
        h_rain[i] = h_records[i].rain_1h;
        h_snow[i] = h_records[i].snow_1h;
        h_clouds[i] = h_records[i].clouds_all;
        h_traffic[i] = h_records[i].traffic_volume;
        h_hour[i] = h_records[i].hour;
        h_day[i] = h_records[i].day_of_week;
        h_month[i] = h_records[i].month;
        h_year[i] = h_records[i].year;
        h_is_weekend[i] = h_records[i].is_weekend;
        h_is_congested[i] = h_records[i].is_congested;
        h_temp_norm[i] = h_records[i].temp_normalized;
        h_traffic_norm[i] = h_records[i].traffic_normalized;
    }

    cudaMalloc(&ds.d_holiday, n * sizeof(int));
    cudaMalloc(&ds.d_temp, n * sizeof(float));
    cudaMalloc(&ds.d_rain_1h, n * sizeof(float));
    cudaMalloc(&ds.d_snow_1h, n * sizeof(float));
    cudaMalloc(&ds.d_clouds_all, n * sizeof(int));
    cudaMalloc(&ds.d_traffic_volume, n * sizeof(int));
    cudaMalloc(&ds.d_hour, n * sizeof(int));
    cudaMalloc(&ds.d_day_of_week, n * sizeof(int));
    cudaMalloc(&ds.d_month, n * sizeof(int));
    cudaMalloc(&ds.d_year, n * sizeof(int));
    cudaMalloc(&ds.d_is_weekend, n * sizeof(int));
    cudaMalloc(&ds.d_is_congested, n * sizeof(int));
    cudaMalloc(&ds.d_temp_normalized, n * sizeof(float));
    cudaMalloc(&ds.d_traffic_normalized, n * sizeof(float));

    cudaMemcpy(ds.d_holiday, h_holiday, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_temp, h_temp, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_rain_1h, h_rain, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_snow_1h, h_snow, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_clouds_all, h_clouds, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_traffic_volume, h_traffic, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_hour, h_hour, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_day_of_week, h_day, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_month, h_month, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_year, h_year, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_is_weekend, h_is_weekend, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_is_congested, h_is_congested, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_temp_normalized, h_temp_norm, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds.d_traffic_normalized, h_traffic_norm, n * sizeof(float), cudaMemcpyHostToDevice);

    free(h_holiday); free(h_temp); free(h_rain); free(h_snow);
    free(h_clouds); free(h_traffic); free(h_hour); free(h_day);
    free(h_month); free(h_year); free(h_is_weekend); free(h_is_congested);
    free(h_temp_norm); free(h_traffic_norm);

    return ds;
}

// Host function: frees all device memory arrays
void free_dataset_gpu(TrafficDatasetGPU &ds) {
    if (ds.d_holiday) cudaFree(ds.d_holiday);
    if (ds.d_temp) cudaFree(ds.d_temp);
    if (ds.d_rain_1h) cudaFree(ds.d_rain_1h);
    if (ds.d_snow_1h) cudaFree(ds.d_snow_1h);
    if (ds.d_clouds_all) cudaFree(ds.d_clouds_all);
    if (ds.d_traffic_volume) cudaFree(ds.d_traffic_volume);
    if (ds.d_hour) cudaFree(ds.d_hour);
    if (ds.d_day_of_week) cudaFree(ds.d_day_of_week);
    if (ds.d_month) cudaFree(ds.d_month);
    if (ds.d_year) cudaFree(ds.d_year);
    if (ds.d_is_weekend) cudaFree(ds.d_is_weekend);
    if (ds.d_is_congested) cudaFree(ds.d_is_congested);
    if (ds.d_temp_normalized) cudaFree(ds.d_temp_normalized);
    if (ds.d_traffic_normalized) cudaFree(ds.d_traffic_normalized);
}

// Reduction kernels and helpers 

// CUDA kernel: performs tree reduction for float array using shared memory
__global__ void reduce_sum_kernel_float(const float *arr, double *block_sums, int n) {
    __shared__ double sdata[BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;

    double x = 0.0;
    if (idx < n) x = (double)arr[idx];
    sdata[tid] = x;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0];
}

// CUDA kernel: performs tree reduction for int array using shared memory
__global__ void reduce_sum_kernel_int(const int *arr, double *block_sums, int n) {
    __shared__ double sdata[BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;

    double x = 0.0;
    if (idx < n) x = (double)arr[idx];
    sdata[tid] = x;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0];
}

// CUDA kernel: performs tree reduction for double array using shared memory
__global__ void reduce_sum_kernel_double(const double *arr, double *block_sums, int n) {
    __shared__ double sdata[BLOCK_SIZE];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;

    double x = 0.0;
    if (idx < n) x = arr[idx];
    sdata[tid] = x;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0];
}

// Host function: launches reduction kernel for floats and sums block results on CPU
double device_reduce_sum_float(const float *d_arr, int n) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    double *d_block_sums = nullptr;
    cudaMalloc(&d_block_sums, blocks * sizeof(double));
    reduce_sum_kernel_float<<<blocks, BLOCK_SIZE>>>(d_arr, d_block_sums, n);
    cudaDeviceSynchronize();
    double *h_block_sums = (double*)malloc(blocks * sizeof(double));
    cudaMemcpy(h_block_sums, d_block_sums, blocks * sizeof(double), cudaMemcpyDeviceToHost);
    double total = 0.0;
    for (int i = 0; i < blocks; ++i) total += h_block_sums[i];
    free(h_block_sums);
    cudaFree(d_block_sums);
    return total;
}

// Host function: launches reduction kernel for ints and sums block results on CPU
double device_reduce_sum_int(const int *d_arr, int n) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    double *d_block_sums = nullptr;
    cudaMalloc(&d_block_sums, blocks * sizeof(double));
    reduce_sum_kernel_int<<<blocks, BLOCK_SIZE>>>(d_arr, d_block_sums, n);
    cudaDeviceSynchronize();
    double *h_block_sums = (double*)malloc(blocks * sizeof(double));
    cudaMemcpy(h_block_sums, d_block_sums, blocks * sizeof(double), cudaMemcpyDeviceToHost);
    double total = 0.0;
    for (int i = 0; i < blocks; ++i) total += h_block_sums[i];
    free(h_block_sums);
    cudaFree(d_block_sums);
    return total;
}

// Host function: launches reduction kernel for doubles and sums block results on CPU
double device_reduce_sum_double(const double *d_arr, int n) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    double *d_block_sums = nullptr;
    cudaMalloc(&d_block_sums, blocks * sizeof(double));
    reduce_sum_kernel_double<<<blocks, BLOCK_SIZE>>>(d_arr, d_block_sums, n);
    cudaDeviceSynchronize();
    double *h_block_sums = (double*)malloc(blocks * sizeof(double));
    cudaMemcpy(h_block_sums, d_block_sums, blocks * sizeof(double), cudaMemcpyDeviceToHost);
    double total = 0.0;
    for (int i = 0; i < blocks; ++i) total += h_block_sums[i];
    free(h_block_sums);
    cudaFree(d_block_sums);
    return total;
}


// Square compute kernels 


// CUDA kernel: computes element-wise squares of float array
__global__ void compute_squares_float_kernel(const float *in, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = in[idx] * in[idx];
}

// CUDA kernel: computes element-wise squares of int array and stores as float
__global__ void compute_squares_int_kernel(const int *in, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = (float)in[idx];
        out[idx] = v * v;
    }
}


// Preprocessing:


// CUDA kernel: normalizes temperature/traffic and computes congestion heuristic per record
__global__ void preprocess_postnorm_kernel(
    int n,
    const float *d_temp,
    const int *d_traffic_volume,
    float mean_temp,
    float mean_traffic,
    float std_temp,
    float std_traffic,
    float *d_temp_normalized,
    float *d_traffic_normalized,
    int *d_is_congested
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double z_temp = (d_temp[idx] - mean_temp) / (std_temp + 1e-9);
    double z_traffic = ((double)d_traffic_volume[idx] - mean_traffic) / (std_traffic + 1e-9);

    double tnorm = tanh(z_temp) + 0.1 * sin(z_temp * 10.0) + 0.05 * cos(z_temp * 20.0);
    double vnorm = tanh(z_traffic) + 0.1 * sin(z_traffic * 8.0) + 0.05 * cos(z_traffic * 15.0);

    d_temp_normalized[idx] = (float)tnorm;
    d_traffic_normalized[idx] = (float)vnorm;

    double congestion_score = 0.0;
    int vol = d_traffic_volume[idx];
    double tmp = d_temp[idx];
    for (int j = 0; j < 10; ++j) {
        congestion_score += sin(vol * j * 0.1) * cos(tmp * j * 0.01);
    }
    d_is_congested[idx] = (congestion_score > 2.0) ? 1 : 0;
}

// Host function: orchestrates preprocessing with multiple passes of GPU computation
void computationally_intensive_preprocess(TrafficDatasetGPU &ds) {
    printf("   Starting intensive preprocessing...\n");
    int n = ds.count;
    if (n <= 0) return;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    float *d_temp_sq = nullptr;
    float *d_traffic_sq = nullptr;
    cudaMalloc(&d_temp_sq, (size_t)n * sizeof(float));
    cudaMalloc(&d_traffic_sq, (size_t)n * sizeof(float));

    for (int pass = 0; pass < COMPLEXITY_MULTIPLIER; ++pass) {
        compute_squares_float_kernel<<<blocks, BLOCK_SIZE>>>(ds.d_temp, d_temp_sq, n);
        compute_squares_int_kernel<<<blocks, BLOCK_SIZE>>>(ds.d_traffic_volume, d_traffic_sq, n);
        cudaDeviceSynchronize();

        double sum_temp = device_reduce_sum_float(ds.d_temp, n);
        double sum_traffic = device_reduce_sum_int(ds.d_traffic_volume, n);
        double sum_temp_sq = device_reduce_sum_float(d_temp_sq, n);
        double sum_traffic_sq = device_reduce_sum_float(d_traffic_sq, n);

        double mean_temp = sum_temp / (double)n;
        double mean_traffic = sum_traffic / (double)n;
        double var_temp = (sum_temp_sq / (double)n) - (mean_temp * mean_temp);
        double var_traffic = (sum_traffic_sq / (double)n) - (mean_traffic * mean_traffic);
        float std_temp = (float)sqrt(fmax(var_temp, 1e-9));
        float std_traffic = (float)sqrt(fmax(var_traffic, 1e-9));

        preprocess_postnorm_kernel<<<blocks, BLOCK_SIZE>>>(
            n,
            ds.d_temp,
            ds.d_traffic_volume,
            (float)mean_temp,
            (float)mean_traffic,
            std_temp,
            std_traffic,
            ds.d_temp_normalized,
            ds.d_traffic_normalized,
            ds.d_is_congested
        );
        cudaDeviceSynchronize();

        printf("   Preprocessing pass %d/%d completed\n", pass + 1, COMPLEXITY_MULTIPLIER);
    }

    cudaFree(d_temp_sq);
    cudaFree(d_traffic_sq);
}


// Statistical analysis: compute complex features and iterative transform


// CUDA kernel: computes complex per-record features using trigonometric/exponential functions
__global__ void compute_complex_features_kernel(
    int n, const int *d_traffic_volume, const float *d_temp, double *d_complex_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double acc = 0.0;
    double traffic = (double)d_traffic_volume[idx];
    double temp = (double)d_temp[idx];
    for (int j = 0; j < 100; ++j) {
        acc += sin(traffic * j * 0.001) * cos(temp * j * 0.01) * exp(-j * 0.1);
    }
    d_complex_features[idx] = acc;
}

// CUDA kernel: applies simple transform using neighbor elements with wrap-around
__global__ void transform_stage_kernel(const double *d_in, double *d_out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double a = d_in[idx];
    double b = d_in[(idx + 1) % n];
    double c = d_in[(idx + 2) % n];
    d_out[idx] = sin(a) + cos(b) + tan(c * 0.1);
}

// CUDA kernel: partial sum reduction for double arrays using shared memory
__global__ void partial_sum_double(const double *d_in, double *d_out, int n) {
    __shared__ double sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    double x = 0.0;
    if (idx < n) x = d_in[idx];
    sdata[tid] = x;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) d_out[blockIdx.x] = sdata[0];
}

// Host function: computes average of device double array using reduction
double device_average_double(double *d_in, int n) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    double *d_block_sums = nullptr;
    cudaMalloc(&d_block_sums, blocks * sizeof(double));
    partial_sum_double<<<blocks, BLOCK_SIZE>>>(d_in, d_block_sums, n);
    cudaDeviceSynchronize();
    double *h_block_sums = (double*)malloc(blocks * sizeof(double));
    cudaMemcpy(h_block_sums, d_block_sums, blocks * sizeof(double), cudaMemcpyDeviceToHost);
    double total = 0.0;
    for (int i = 0; i < blocks; ++i) total += h_block_sums[i];
    free(h_block_sums);
    cudaFree(d_block_sums);
    return total / (double)n;
}

// Host function: performs iterative statistical analysis with multiple GPU transforms
void extreme_statistical_analysis(TrafficDatasetGPU &ds) {
    printf("   Performing extreme statistical analysis...\n");
    int n = ds.count;
    if (n <= 0) return;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    double *d_complex_features = nullptr;
    cudaMalloc(&d_complex_features, (size_t)n * sizeof(double));

    compute_complex_features_kernel<<<blocks, BLOCK_SIZE>>>(n, ds.d_traffic_volume, ds.d_temp, d_complex_features);
    cudaDeviceSynchronize();

    double *d_stage_a = nullptr;
    double *d_stage_b = nullptr;
    cudaMalloc(&d_stage_a, (size_t)n * sizeof(double));
    cudaMalloc(&d_stage_b, (size_t)n * sizeof(double));

    cudaMemcpy(d_stage_a, d_complex_features, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice);

    for (int iteration = 0; iteration < COMPLEXITY_MULTIPLIER; ++iteration) {
        double *d_in = d_stage_a;
        double *d_out = d_stage_b;
        for (int depth = 0; depth < 5; ++depth) {
            transform_stage_kernel<<<blocks, BLOCK_SIZE>>>(d_in, d_out, n);
            cudaDeviceSynchronize();
            double *tmp = d_in; d_in = d_out; d_out = tmp;
        }
        double avg = device_average_double(d_in, n);
        printf("   Statistical iteration %d: result = %f\n", iteration, avg);

        cudaMemcpy(d_stage_a, d_complex_features, (size_t)n * sizeof(double), cudaMemcpyDeviceToDevice);
    }

    cudaFree(d_complex_features);
    cudaFree(d_stage_a);
    cudaFree(d_stage_b);
}


// Massive correlations 


// CUDA kernel: computes partial sums for correlation between two features using grid-stride loops
__global__ void correlation_pair_partial_sums(
    const double *features, int sample_size, int fstride,
    int idx_i, int idx_j,
    double *block_sum_x, double *block_sum_y, double *block_sum_xy, double *block_sum_x2, double *block_sum_y2) {

    __shared__ double shared_mem[5 * BLOCK_SIZE];
    double *sx = shared_mem + 0 * BLOCK_SIZE;
    double *sy = shared_mem + 1 * BLOCK_SIZE;
    double *sxy = shared_mem + 2 * BLOCK_SIZE;
    double *sx2 = shared_mem + 3 * BLOCK_SIZE;
    double *sy2 = shared_mem + 4 * BLOCK_SIZE;

    int tid = threadIdx.x;
    int global_thread_idx = blockIdx.x * blockDim.x + tid;
    double sumx = 0.0, sumy = 0.0, sumxy = 0.0, sumx2 = 0.0, sumy2 = 0.0;

    for (int k = global_thread_idx; k < sample_size; k += gridDim.x * blockDim.x) {
        double x = features[(size_t)idx_i * fstride + k];
        double y = features[(size_t)idx_j * fstride + k];
        sumx += x;
        sumy += y;
        sumxy += x * y;
        sumx2 += x * x;
        sumy2 += y * y;
    }

    sx[tid] = sumx;
    sy[tid] = sumy;
    sxy[tid] = sumxy;
    sx2[tid] = sumx2;
    sy2[tid] = sumy2;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sx[tid] += sx[tid + s];
            sy[tid] += sy[tid + s];
            sxy[tid] += sxy[tid + s];
            sx2[tid] += sx2[tid + s];
            sy2[tid] += sy2[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_sum_x[blockIdx.x] = sx[0];
        block_sum_y[blockIdx.x] = sy[0];
        block_sum_xy[blockIdx.x] = sxy[0];
        block_sum_x2[blockIdx.x] = sx2[0];
        block_sum_y2[blockIdx.x] = sy2[0];
    }
}

// Host function: computes correlation matrix between multiple features using GPU kernels
void massively_parallel_correlations(TrafficDatasetGPU &ds) {
    printf("   Computing massive correlation matrix...\n");
    int num_features = 10;
    int sample_size = ds.count / 100;
    if (sample_size < 1) sample_size = ds.count;
    
    double *h_features = (double*)malloc((size_t)num_features * sample_size * sizeof(double));
    if (!h_features) { fprintf(stderr, "Failed to allocate host features\n"); return; }
    
    int *h_traffic = (int*)malloc(ds.count * sizeof(int));
    float *h_temp = (float*)malloc(ds.count * sizeof(float));
    float *h_rain = (float*)malloc(ds.count * sizeof(float));
    float *h_snow = (float*)malloc(ds.count * sizeof(float));
    int *h_clouds = (int*)malloc(ds.count * sizeof(int));
    int *h_hour = (int*)malloc(ds.count * sizeof(int));
    int *h_day = (int*)malloc(ds.count * sizeof(int));
    int *h_month = (int*)malloc(ds.count * sizeof(int));
    
    cudaMemcpy(h_traffic, ds.d_traffic_volume, (size_t)ds.count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_temp, ds.d_temp, (size_t)ds.count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rain, ds.d_rain_1h, (size_t)ds.count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_snow, ds.d_snow_1h, (size_t)ds.count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_clouds, ds.d_clouds_all, (size_t)ds.count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_hour, ds.d_hour, (size_t)ds.count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_day, ds.d_day_of_week, (size_t)ds.count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_month, ds.d_month, (size_t)ds.count * sizeof(int), cudaMemcpyDeviceToHost);
    
    for (int i = 0; i < sample_size; ++i) {
        h_features[(size_t)0 * sample_size + i] = (double)h_traffic[i];
        h_features[(size_t)1 * sample_size + i] = (double)h_temp[i];
        h_features[(size_t)2 * sample_size + i] = (double)h_rain[i];
        h_features[(size_t)3 * sample_size + i] = (double)h_snow[i];
        h_features[(size_t)4 * sample_size + i] = (double)h_clouds[i];
        h_features[(size_t)5 * sample_size + i] = (double)h_hour[i];
        h_features[(size_t)6 * sample_size + i] = (double)h_day[i];
        h_features[(size_t)7 * sample_size + i] = (double)h_month[i];
        h_features[(size_t)8 * sample_size + i] = sin(h_traffic[i] * 0.01) * cos(h_temp[i] * 0.1);
        h_features[(size_t)9 * sample_size + i] = exp(-fabs(h_traffic[i] - 3000) * 0.001);
    }
    
    free(h_traffic); free(h_temp); free(h_rain); free(h_snow);
    free(h_clouds); free(h_hour); free(h_day); free(h_month);
    
    double *d_features = nullptr;
    cudaMalloc(&d_features, (size_t)num_features * sample_size * sizeof(double));
    cudaMemcpy(d_features, h_features, (size_t)num_features * sample_size * sizeof(double), cudaMemcpyHostToDevice);
    free(h_features);
    
    int blocks = 128;
    double *d_block_sum_x = nullptr, *d_block_sum_y = nullptr, *d_block_sum_xy = nullptr, *d_block_sum_x2 = nullptr, *d_block_sum_y2 = nullptr;
    cudaMalloc(&d_block_sum_x, blocks * sizeof(double));
    cudaMalloc(&d_block_sum_y, blocks * sizeof(double));
    cudaMalloc(&d_block_sum_xy, blocks * sizeof(double));
    cudaMalloc(&d_block_sum_x2, blocks * sizeof(double));
    cudaMalloc(&d_block_sum_y2, blocks * sizeof(double));
    
    int total_correlation_pairs = 0;
    
    clock_t correlation_start_time = clock();
    
    for (int iter = 0; iter < COMPLEXITY_MULTIPLIER; ++iter) {
        int pairs_this_iteration = 0;
        
        for (int i = 0; i < num_features; ++i) {
            for (int j = i + 1; j < num_features; ++j) {
                correlation_pair_partial_sums<<<blocks, BLOCK_SIZE>>>(
                    d_features, sample_size, sample_size, i, j,
                    d_block_sum_x, d_block_sum_y, d_block_sum_xy, d_block_sum_x2, d_block_sum_y2
                );
                cudaDeviceSynchronize();
                
                double *h_bs_x = (double*)malloc(blocks * sizeof(double));
                double *h_bs_y = (double*)malloc(blocks * sizeof(double));
                double *h_bs_xy = (double*)malloc(blocks * sizeof(double));
                double *h_bs_x2 = (double*)malloc(blocks * sizeof(double));
                double *h_bs_y2 = (double*)malloc(blocks * sizeof(double));
                cudaMemcpy(h_bs_x, d_block_sum_x, blocks * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bs_y, d_block_sum_y, blocks * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bs_xy, d_block_sum_xy, blocks * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bs_x2, d_block_sum_x2, blocks * sizeof(double), cudaMemcpyDeviceToHost);
                cudaMemcpy(h_bs_y2, d_block_sum_y2, blocks * sizeof(double), cudaMemcpyDeviceToHost);
                
                double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0, sum_y2 = 0;
                for (int b = 0; b < blocks; ++b) {
                    sum_x += h_bs_x[b];
                    sum_y += h_bs_y[b];
                    sum_xy += h_bs_xy[b];
                    sum_x2 += h_bs_x2[b];
                    sum_y2 += h_bs_y2[b];
                }
                
                free(h_bs_x); free(h_bs_y); free(h_bs_xy); free(h_bs_x2); free(h_bs_y2);
                
                double numerator = (double)sample_size * sum_xy - sum_x * sum_y;
                double denom = sqrt(fmax(0.0, (double)sample_size * sum_x2 - sum_x * sum_x) * 
                                   fmax(0.0, (double)sample_size * sum_y2 - sum_y * sum_y));
                if (denom != 0.0) {
                    double corr = numerator / denom;
                    (void)corr;
                    pairs_this_iteration++;
                }
            }
        }
        
        total_correlation_pairs += pairs_this_iteration;
        
        printf("   Correlation iteration %d: %d pairs computed\n", iter, total_correlation_pairs);
        
        if (iter < COMPLEXITY_MULTIPLIER - 1) {
            clock_t end_time = clock();
            double elapsed = ((double)(end_time - correlation_start_time)) / CLOCKS_PER_SEC;
            if (elapsed < 0.01) {
                volatile int dummy = 0;
                for (int d = 0; d < 1000; d++) dummy++;
            }
        }
    }
    
    cudaFree(d_features);
    cudaFree(d_block_sum_x);
    cudaFree(d_block_sum_y);
    cudaFree(d_block_sum_xy);
    cudaFree(d_block_sum_x2);
    cudaFree(d_block_sum_y2);
}


// Temporal analysis


// Host/device function: computes flattened index for 4D temporal cube
__host__ __device__ inline int flatten4(int h, int d, int m, int y) {
    return (((h * DAYS + d) * MONTHS + m) * YEARS + y);
}

// CUDA kernel: accumulates counts and traffic sums into 4D temporal cube using atomics
__global__ void temporal_cube_accumulate_kernel(
    int n, const int *d_hour, const int *d_day_of_week, const int *d_month, const int *d_year, const int *d_traffic,
    int *d_temporal_cube, double *d_traffic_cube)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    int h = d_hour[idx];
    int d = d_day_of_week[idx];
    int m = d_month[idx] - 1;
    int y = d_year[idx] - 2012;
    if (h < 0 || h >= HOURS || d < 0 || d >= DAYS || m < 0 || m >= MONTHS || y < 0 || y >= YEARS) return;
    int flat = flatten4(h, d, m, y);
    atomicAdd(&d_temporal_cube[flat], 1);
    atomicAdd(&d_traffic_cube[flat], (double)d_traffic[idx]);
}

// CUDA kernel: computes pattern correlation between all time slot pairs
__global__ void temporal_pattern_pair_kernel(
    const int *d_temporal_cube, const double *d_traffic_cube, double *d_out, int total_slots)
{
    size_t pairIdx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_pairs = (size_t)total_slots * (size_t)total_slots;
    if (pairIdx >= total_pairs) return;
    int slot1 = (int)(pairIdx / total_slots);
    int slot2 = (int)(pairIdx % total_slots);

    int h1 = slot1 / (DAYS * MONTHS);
    int rem1 = slot1 % (DAYS * MONTHS);
    int d1 = rem1 / MONTHS;
    int m1 = rem1 % MONTHS;

    int h2 = slot2 / (DAYS * MONTHS);
    int rem2 = slot2 % (DAYS * MONTHS);
    int d2 = rem2 / MONTHS;
    int m2 = rem2 % MONTHS;

    double pattern_corr = 0.0;
    for (int y = 0; y < YEARS; ++y) {
        int idx1 = flatten4(h1, d1, m1, y);
        int idx2 = flatten4(h2, d2, m2, y);
        int cnt1 = d_temporal_cube[idx1];
        int cnt2 = d_temporal_cube[idx2];
        double val1 = (cnt1 > 0) ? (d_traffic_cube[idx1] / cnt1) : 0.0;
        double val2 = (cnt2 > 0) ? (d_traffic_cube[idx2] / cnt2) : 0.0;
        pattern_corr += val1 * val2;
    }
    d_out[pairIdx] = fabs(pattern_corr);
}

// Host function: performs temporal pattern analysis using 4D cube accumulation
void complex_temporal_analysis(TrafficDatasetGPU &ds) {
    printf("   Performing complex temporal pattern analysis...\n");
    int n = ds.count;
    if (n <= 0) return;
    int total_slots = HOURS * DAYS * MONTHS;
    size_t cube_elems = (size_t)total_slots * YEARS;

    int *d_temporal_cube = nullptr;
    double *d_traffic_cube = nullptr;
    cudaMalloc(&d_temporal_cube, cube_elems * sizeof(int));
    cudaMalloc(&d_traffic_cube, cube_elems * sizeof(double));
    cudaMemset(d_temporal_cube, 0, cube_elems * sizeof(int));
    cudaMemset(d_traffic_cube, 0, cube_elems * sizeof(double));

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    temporal_cube_accumulate_kernel<<<blocks, BLOCK_SIZE>>>(
        n, ds.d_hour, ds.d_day_of_week, ds.d_month, ds.d_year, ds.d_traffic_volume,
        d_temporal_cube, d_traffic_cube
    );
    cudaDeviceSynchronize();

    size_t total_pairs = (size_t)total_slots * (size_t)total_slots;
    double *d_pair_out = nullptr;
    cudaMalloc(&d_pair_out, total_pairs * sizeof(double));

    size_t threadsPerBlock = BLOCK_SIZE;
    size_t numBlocks = (total_pairs + threadsPerBlock - 1) / threadsPerBlock;
    int iterCount = COMPLEXITY_MULTIPLIER / 2;
    for (int iter = 0; iter < iterCount; ++iter) {
        temporal_pattern_pair_kernel<<<(int)numBlocks, (int)threadsPerBlock>>>(
            d_temporal_cube, d_traffic_cube, d_pair_out, total_slots
        );
        cudaDeviceSynchronize();

        int blocksSum = ((int)total_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
        double *d_block_sums = nullptr;
        cudaMalloc(&d_block_sums, blocksSum * sizeof(double));
        partial_sum_double<<<blocksSum, BLOCK_SIZE>>>(d_pair_out, d_block_sums, (int)total_pairs);
        cudaDeviceSynchronize();
        double *h_block_sums = (double*)malloc(blocksSum * sizeof(double));
        cudaMemcpy(h_block_sums, d_block_sums, blocksSum * sizeof(double), cudaMemcpyDeviceToHost);
        double total_pattern_strength = 0.0;
        for (int b = 0; b < blocksSum; ++b) total_pattern_strength += h_block_sums[b];
        free(h_block_sums);
        cudaFree(d_block_sums);

        printf("   Temporal iteration %d: pattern strength = %f\n", iter, total_pattern_strength);
    }

    cudaFree(d_temporal_cube);
    cudaFree(d_traffic_cube);
    cudaFree(d_pair_out);
}


// ML predictions

// CUDA kernel: simple MLP forward pass computing loss per record
__global__ void ml_forward_kernel(
    int n, const int *d_traffic, const float *d_temp, const int *d_is_congested,
    double *d_losses)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double hidden1[20];
    for (int j = 0; j < 20; ++j) {
        hidden1[j] = tanh(d_traffic[idx] * 0.001 + d_temp[idx] * 0.01);
    }
    double hidden2[10];
    for (int j = 0; j < 10; ++j) {
        double acc = 0.0;
        for (int k = 0; k < 20; ++k) acc += hidden1[k] * 0.1;
        hidden2[j] = tanh(acc);
    }
    double output = 0.0;
    for (int j = 0; j < 10; ++j) output += hidden2[j] * 0.1;
    double expected = d_is_congested[idx] ? 1.0 : 0.0;
    double loss = (output - expected) * (output - expected);
    d_losses[idx] = loss;
}

// Host function: runs ML training epochs with batched GPU kernel execution
void advanced_machine_learning_predictions(TrafficDatasetGPU &ds) {
    printf("   Running advanced ML predictions...\n");
    int training_size = ds.count / 10;
    if (training_size < 1) training_size = ds.count;
    int batch_size = 100;
    int epochs = 5;

    double *d_losses = nullptr;
    cudaMalloc(&d_losses, (size_t)training_size * sizeof(double));

    for (int epoch = 0; epoch < epochs; ++epoch) {
        printf("   Epoch %d/%d\n", epoch + 1, epochs);
        double total_loss = 0.0;
        int num_batches = training_size / batch_size;
        if (num_batches < 1) num_batches = 1;

        for (int batch = 0; batch < num_batches; ++batch) {
            if (batch % 100 == 0) {
                fflush(stdout);
            }
            int start = batch * batch_size;
            int end = start + batch_size;
            if (end > training_size) end = training_size;
            int curN = end - start;
            if (curN <= 0) continue;
            int blocks = (curN + BLOCK_SIZE - 1) / BLOCK_SIZE;

            int *d_traffic_offset = ds.d_traffic_volume + start;
            float *d_temp_offset = ds.d_temp + start;
            int *d_is_congested_offset = ds.d_is_congested + start;
            double *d_losses_offset = d_losses + start;

            ml_forward_kernel<<<blocks, BLOCK_SIZE>>>(curN, d_traffic_offset, d_temp_offset, d_is_congested_offset, d_losses_offset);
            cudaDeviceSynchronize();
        }

        double *h_losses = (double*)malloc(training_size * sizeof(double));
        cudaMemcpy(h_losses, d_losses, training_size * sizeof(double), cudaMemcpyDeviceToHost);
        double s = 0.0;
        for (int i = 0; i < training_size; ++i) s += h_losses[i];
        free(h_losses);

        total_loss = s;
        printf("   ML Epoch %d: Average Loss = %f\n", epoch + 1, total_loss / training_size);
    }

    cudaFree(d_losses);
}

int main() {
    printf("=== MASSIVE TRAFFIC ANALYSIS ===\n");
    printf("This preserves printouts and runs GPU kernels for heavy work.\n\n");

    clock_t total_start = clock();

    printf("1. LOADING 20 MILLION RECORDS...\n");
    clock_t load_start = clock();
    int count = 0;
    TrafficRecord *h_records = load_massive_dataset_host("massive_traffic_data.csv", count);
    clock_t load_end = clock();
    if (!h_records || count == 0) {
        fprintf(stderr, "Failed to load dataset; exiting.\n");
        return 1;
    }

    printf("Transferring data to GPU ...\n");
    TrafficDatasetGPU ds = allocate_and_copy_to_device(h_records, count);

    free(h_records);

    printf("2. COMPUTATIONALLY INTENSIVE PREPROCESSING...\n");
    clock_t preprocess_start = clock();
    computationally_intensive_preprocess(ds);
    cudaDeviceSynchronize();
    clock_t preprocess_end = clock();

    printf("3. EXTREME STATISTICAL ANALYSIS...\n");
    clock_t stats_start = clock();
    extreme_statistical_analysis(ds);
    cudaDeviceSynchronize();
    clock_t stats_end = clock();

    printf("4. MASSIVE CORRELATION COMPUTATIONS...\n");
    clock_t correlation_start = clock();
    massively_parallel_correlations(ds);
    cudaDeviceSynchronize();
    clock_t correlation_end = clock();

    printf("5. COMPLEX TEMPORAL PATTERN ANALYSIS...\n");
    clock_t temporal_start = clock();
    complex_temporal_analysis(ds);
    cudaDeviceSynchronize();
    clock_t temporal_end = clock();

    printf("6. ADVANCED MACHINE LEARNING PREDICTIONS...\n");
    clock_t predict_start = clock();
    advanced_machine_learning_predictions(ds);
    cudaDeviceSynchronize();
    clock_t predict_end = clock();

    clock_t total_end = clock();

    double total_time = ((double)(total_end - total_start)) / CLOCKS_PER_SEC;
    double load_time = ((double)(load_end - load_start)) / CLOCKS_PER_SEC;
    double preprocess_time = ((double)(preprocess_end - preprocess_start)) / CLOCKS_PER_SEC;
    double stats_time = ((double)(stats_end - stats_start)) / CLOCKS_PER_SEC;
    double correlation_time = ((double)(correlation_end - correlation_start)) / CLOCKS_PER_SEC;
    double temporal_time = ((double)(temporal_end - temporal_start)) / CLOCKS_PER_SEC;
    double predict_time = ((double)(predict_end - predict_start)) / CLOCKS_PER_SEC;

    printf("\n=== EXTREME COMPUTATION COMPLETED ===\n");
    printf("Total Execution Time: %.2f seconds (%.2f minutes)\n", total_time, total_time / 60.0);
    printf("Load Time:           %.2f seconds\n", load_time);
    printf("Preprocess Time:     %.2f seconds\n", preprocess_time);
    printf("Statistics Time:     %.2f seconds\n", stats_time);
    printf("Correlation Time:    %.2f seconds\n", correlation_time);
    printf("Temporal Analysis:   %.2f seconds\n", temporal_time);
    printf("Prediction Time:     %.2f seconds\n", predict_time);

    free_dataset_gpu(ds);

    return 0;
}