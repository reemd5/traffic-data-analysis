#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>

#ifndef M_PI_2
#define M_PI_2 1.5707963267948966
#endif

#define MAX_RECORDS 20000000
#define MAX_LINE_LENGTH 256
#define HOURS 24
#define DAYS 7
#define MONTHS 12
#define YEARS 10
#define TEMP_BINS 100
#define COMPLEXITY_MULTIPLIER 50

typedef struct
{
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

typedef struct
{
    TrafficRecord *records;
    int count;
} TrafficDataset;

typedef struct
{
    TrafficDataset *dataset;
    int start;
    int end;
} ThreadRange;

typedef struct
{
    double *features;
    int start;
    int end;
    int depth;
    double result;
} StatThreadData;

typedef struct
{
    TrafficDataset *dataset;
    int start;
    int end;
    double result;
} TemporalThreadData;

typedef struct
{
    TrafficDataset *dataset;
    int start;
    int end;
    double result;
} MLThreadData;

typedef struct
{
    double **features;
    int start;
    int end;
    int num_features;
    int sample_size;
    atomic_int *count;
} CorrelationThreadData;

TrafficDataset *load_massive_dataset(const char *filename);
void computationally_intensive_preprocess(TrafficDataset *dataset, int num_threads);
void extreme_statistical_analysis(TrafficDataset *dataset, int num_threads);
void massively_parallel_correlations(TrafficDataset *dataset, int num_threads);
void complex_temporal_analysis(TrafficDataset *dataset, int num_threads);
void advanced_machine_learning_predictions(TrafficDataset *dataset, int num_threads);

int main()
{
    int num_threads;
    printf("Enter number of threads: ");
    scanf("%d", &num_threads);

    printf("=== MASSIVE TRAFFIC ANALYSIS - PARALLEL VERSION ===\n");
    printf("This may take several minutes...\n\n");

    clock_t total_start = clock();

    printf("1. LOADING 20 MILLION RECORDS...\n");
    clock_t load_start = clock();
    TrafficDataset *dataset = load_massive_dataset("massive_traffic_data.csv");
    if (!dataset || dataset->count == 0)
    {
        printf("Failed to load dataset!\n");
        return 1;
    }
    clock_t load_end = clock();

    printf("2. COMPUTATIONALLY INTENSIVE PREPROCESSING...\n");
    clock_t preprocess_start = clock();
    computationally_intensive_preprocess(dataset, num_threads);
    clock_t preprocess_end = clock();

    printf("3. EXTREME STATISTICAL ANALYSIS...\n");
    clock_t stats_start = clock();
    extreme_statistical_analysis(dataset, num_threads);
    clock_t stats_end = clock();

    printf("4. MASSIVE CORRELATION COMPUTATIONS...\n");
    clock_t correlation_start = clock();
    massively_parallel_correlations(dataset, num_threads);
    clock_t correlation_end = clock();

    printf("5. COMPLEX TEMPORAL PATTERN ANALYSIS...\n");
    clock_t temporal_start = clock();
    complex_temporal_analysis(dataset, num_threads);
    clock_t temporal_end = clock();

    printf("6. ADVANCED MACHINE LEARNING PREDICTIONS...\n");
    clock_t predict_start = clock();
    advanced_machine_learning_predictions(dataset, num_threads);
    clock_t predict_end = clock();

    clock_t total_end = clock();

    double total_time = (double)(total_end - total_start) / CLOCKS_PER_SEC;
    double load_time = (double)(load_end - load_start) / CLOCKS_PER_SEC;
    double preprocess_time = (double)(preprocess_end - preprocess_start) / CLOCKS_PER_SEC;
    double stats_time = (double)(stats_end - stats_start) / CLOCKS_PER_SEC;
    double correlation_time = (double)(correlation_end - correlation_start) / CLOCKS_PER_SEC;
    double temporal_time = (double)(temporal_end - temporal_start) / CLOCKS_PER_SEC;
    double predict_time = (double)(predict_end - predict_start) / CLOCKS_PER_SEC;

    printf("\n=== EXTREME COMPUTATION COMPLETED ===\n");
    printf("Total Execution Time: %.2f seconds (%.2f minutes)\n", total_time, total_time / 60);
    printf("Load Time:           %.2f seconds\n", load_time);
    printf("Preprocess Time:     %.2f seconds\n", preprocess_time);
    printf("Statistics Time:     %.2f seconds\n", stats_time);
    printf("Correlation Time:    %.2f seconds\n", correlation_time);
    printf("Temporal Analysis:   %.2f seconds\n", temporal_time);
    printf("Prediction Time:     %.2f seconds\n", predict_time);

    free(dataset->records);
    free(dataset);

    return 0;
}

TrafficDataset *load_massive_dataset(const char *filename)
{
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        printf("Error: Cannot open massive dataset!\n");
        return NULL;
    }

    TrafficDataset *dataset = malloc(sizeof(TrafficDataset));
    dataset->records = malloc(MAX_RECORDS * sizeof(TrafficRecord));
    dataset->count = 0;

    char line[MAX_LINE_LENGTH];
    fgets(line, sizeof(line), file);

    int progress_interval = MAX_RECORDS / 100;

    while (fgets(line, sizeof(line), file) && dataset->count < MAX_RECORDS)
    {
        TrafficRecord *rec = &dataset->records[dataset->count];
        char *token = strtok(line, ",");
        if (token)
            strncpy(rec->date_time, token, sizeof(rec->date_time) - 1);

        token = strtok(NULL, ",");
        rec->holiday = token && strcmp(token, "None") != 0;

        token = strtok(NULL, ",");
        rec->temp = token ? atof(token) : 0.0;

        token = strtok(NULL, ",");
        rec->rain_1h = token ? atof(token) : 0.0;

        token = strtok(NULL, ",");
        rec->snow_1h = token ? atof(token) : 0.0;

        token = strtok(NULL, ",");
        rec->clouds_all = token ? atoi(token) : 0;

        strtok(NULL, ","); 
        strtok(NULL, ","); 

        token = strtok(NULL, "\n");
        rec->traffic_volume = token ? atoi(token) : 0;

        int y, m, d, h, min, sec;
        if (sscanf(rec->date_time, "%d-%d-%d %d:%d:%d", &y, &m, &d, &h, &min, &sec) == 6)
        {
            rec->year = y;
            rec->month = m;
            rec->hour = h;
            rec->day_of_week = (d + m + y) % 7;
            rec->is_weekend = (rec->day_of_week == 0 || rec->day_of_week == 6);
        }

        dataset->count++;
        if (dataset->count % progress_interval == 0)
        {
            printf("Loading: %d%% (%d records)\r", (dataset->count * 100) / MAX_RECORDS, dataset->count);
            fflush(stdout);
        }
    }

    fclose(file);
    printf("\nLoaded %d million records\n", dataset->count / 1000000);
    return dataset;
}

void *preprocess_thread(void *arg)
{
    ThreadRange *range = (ThreadRange *)arg;
    TrafficDataset *dataset = range->dataset;
    int start = range->start;
    int end = range->end;

    double sum_temp = 0.0, sum_traffic = 0.0, sum_temp_sq = 0.0, sum_traffic_sq = 0.0;

    for (int i = start; i < end; i++)
    {
        sum_temp += dataset->records[i].temp;
        sum_traffic += dataset->records[i].traffic_volume;
        sum_temp_sq += dataset->records[i].temp * dataset->records[i].temp;
        sum_traffic_sq += dataset->records[i].traffic_volume * dataset->records[i].traffic_volume;
    }

    double mean_temp = sum_temp / (end - start);
    double mean_traffic = sum_traffic / (end - start);
    double std_temp = sqrt(sum_temp_sq / (end - start) - mean_temp * mean_temp);
    double std_traffic = sqrt(sum_traffic_sq / (end - start) - mean_traffic * mean_traffic);

    for (int i = start; i < end; i++)
    {
        double z_temp = (dataset->records[i].temp - mean_temp) / std_temp;
        double z_traffic = (dataset->records[i].traffic_volume - mean_traffic) / std_traffic;
        dataset->records[i].temp_normalized = tanh(z_temp) + 0.1 * sin(z_temp * 10) + 0.05 * cos(z_temp * 20);
        dataset->records[i].traffic_normalized = tanh(z_traffic) + 0.1 * sin(z_traffic * 8) + 0.05 * cos(z_traffic * 15);

        double congestion_score = 0.0;
        for (int j = 0; j < 10; j++)
            congestion_score += sin(dataset->records[i].traffic_volume * j * 0.1) * cos(dataset->records[i].temp * j * 0.01);
        dataset->records[i].is_congested = (congestion_score > 2.0) ? 1 : 0;
    }
    return NULL;
}

void computationally_intensive_preprocess(TrafficDataset *dataset, int num_threads)
{
    printf("   Starting intensive preprocessing...\n");
    for (int pass = 0; pass < COMPLEXITY_MULTIPLIER; pass++)
    {
        pthread_t threads[num_threads];
        ThreadRange ranges[num_threads];
        int chunk = dataset->count / num_threads;
        for (int t = 0; t < num_threads; t++)
        {
            ranges[t].dataset = dataset;
            ranges[t].start = t * chunk;
            ranges[t].end = (t == num_threads - 1) ? dataset->count : (t + 1) * chunk;
            pthread_create(&threads[t], NULL, preprocess_thread, &ranges[t]);
        }
        for (int t = 0; t < num_threads; t++)
            pthread_join(threads[t], NULL);
        printf("   Preprocessing pass %d/%d completed\n", pass + 1, COMPLEXITY_MULTIPLIER);
    }
}

double calculate_complex_statistic(double *data, int n, int depth)
{
    if (depth <= 0 || n <= 1)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++)
            if (!isnan(data[i]) && !isinf(data[i]))
                sum += data[i];
        return (n > 0) ? sum / n : 0.0;
    }

    double *transformed = malloc(n * sizeof(double));
    if (!transformed)
        return 0.0;

    for (int i = 0; i < n; i++)
    {
        double a = data[i];
        double b = data[(i + 1) % n];
        double c = data[(i + 2) % n] * 0.1;

        const double eps = 1e-6;
        double mod = fmod(fabs(c), M_PI_2);
        if (mod < eps || mod > M_PI_2 - eps)
            c = (c > 0) ? M_PI_2 - eps : -M_PI_2 + eps;

        double val = sin(a) + cos(b) + tan(c);
        if (isnan(val) || isinf(val))
            val = 0.0;
        transformed[i] = val;
    }

    double result = calculate_complex_statistic(transformed, n, depth - 1);
    free(transformed);
    return isnan(result) || isinf(result) ? 0.0 : result;
}

void *stat_thread_func(void *arg)
{
    StatThreadData *data = (StatThreadData *)arg;
    data->result = calculate_complex_statistic(data->features + data->start, data->end - data->start, data->depth);
    return NULL;
}

void extreme_statistical_analysis(TrafficDataset *dataset, int num_threads)
{
    printf("   Performing extreme statistical analysis...\n");

    int n = dataset->count;
    double *complex_features = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++)
    {
        double traffic = dataset->records[i].traffic_volume;
        double temp = dataset->records[i].temp;
        complex_features[i] = 0.0;
        for (int j = 0; j < 100; j++)
            complex_features[i] += sin(traffic * j * 0.001) * cos(temp * j * 0.01) * exp(-j * 0.1);
    }

    int chunk = (n + num_threads - 1) / num_threads;
    for (int iter = 0; iter < COMPLEXITY_MULTIPLIER; iter++)
    {
        pthread_t threads[num_threads];
        StatThreadData thread_data[num_threads];
        for (int t = 0; t < num_threads; t++)
        {
            int start = t * chunk;
            int end = (t == num_threads - 1) ? n : (t + 1) * chunk;
            thread_data[t].features = complex_features;
            thread_data[t].start = start;
            thread_data[t].end = end;
            thread_data[t].depth = 5;
            pthread_create(&threads[t], NULL, stat_thread_func, &thread_data[t]);
        }

        double iter_result = 0.0;
        for (int t = 0; t < num_threads; t++)
        {
            pthread_join(threads[t], NULL);
            iter_result += thread_data[t].result;
        }
        printf("   Statistical iteration %d: result = %f\n", iter + 1, iter_result);
    }
    free(complex_features);
}

void *correlation_thread(void *arg)
{
    CorrelationThreadData *data = (CorrelationThreadData *)arg;
    int local_count = 0;

    for (int i = data->start; i < data->end; i++)
    {
        for (int j = i + 1; j < data->num_features; j++)
        {
            double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0, sum_y2 = 0;
            for (int k = 0; k < data->sample_size; k++)
            {
                sum_x += data->features[i][k];
                sum_y += data->features[j][k];
                sum_xy += data->features[i][k] * data->features[j][k];
                sum_x2 += data->features[i][k] * data->features[i][k];
                sum_y2 += data->features[j][k] * data->features[j][k];
            }
            double denom = sqrt((data->sample_size * sum_x2 - sum_x * sum_x) *
                                (data->sample_size * sum_y2 - sum_y * sum_y));
            if (denom != 0)
                local_count++;
        }
    }

    atomic_fetch_add(data->count, local_count);
    return NULL;
}

void massively_parallel_correlations(TrafficDataset *dataset, int num_threads)
{
    printf("   Computing massive correlation matrix...\n");
    int num_features = 10;
    int sample_size = dataset->count / 100;
    double **features = malloc(num_features * sizeof(double *));
    for (int i = 0; i < num_features; i++)
        features[i] = malloc(sample_size * sizeof(double));

    for (int i = 0; i < sample_size; i++)
    {
        TrafficRecord *rec = &dataset->records[i];
        features[0][i] = rec->traffic_volume;
        features[1][i] = rec->temp;
        features[2][i] = rec->rain_1h;
        features[3][i] = rec->snow_1h;
        features[4][i] = rec->clouds_all;
        features[5][i] = rec->hour;
        features[6][i] = rec->day_of_week;
        features[7][i] = rec->month;
        features[8][i] = sin(rec->traffic_volume * 0.01) * cos(rec->temp * 0.1);
        features[9][i] = exp(-fabs(rec->traffic_volume - 3000) * 0.001);
    }

    int chunk = (num_features + num_threads - 1) / num_threads;
    for (int iter = 0; iter < COMPLEXITY_MULTIPLIER; iter++)
    {
        pthread_t threads[num_threads];
        CorrelationThreadData thread_data[num_threads];
        atomic_int correlation_count = 0;

        for (int t = 0; t < num_threads; t++)
        {
            thread_data[t].features = features;
            thread_data[t].num_features = num_features;
            thread_data[t].sample_size = sample_size;
            thread_data[t].start = t * chunk;
            thread_data[t].end = (t == num_threads - 1) ? num_features : (t + 1) * chunk;
            thread_data[t].count = &correlation_count;
            pthread_create(&threads[t], NULL, correlation_thread, &thread_data[t]);
        }

        for (int t = 0; t < num_threads; t++)
            pthread_join(threads[t], NULL);
        printf("   Correlation iteration %d: %d pairs computed\n", iter + 1, correlation_count);
    }

    for (int i = 0; i < num_features; i++)
        free(features[i]);
    free(features);
}

void *temporal_thread_func(void *arg)
{
    TemporalThreadData *data = (TemporalThreadData *)arg;
    double local_result = 0.0;
    for (int i = data->start; i < data->end; i++)
    {
        TrafficRecord *rec = &data->dataset->records[i];
        double pattern = sin(rec->hour * 0.1) + cos(rec->day_of_week * 0.2);
        pattern *= (rec->traffic_normalized + rec->temp_normalized);
        local_result += tanh(pattern) + 0.01 * sin(pattern * 10);
    }
    data->result = local_result;
    return NULL;
}

void complex_temporal_analysis(TrafficDataset *dataset, int num_threads)
{
    printf("   Performing complex temporal analysis...\n");
    pthread_t threads[num_threads];
    TemporalThreadData thread_data[num_threads];
    int chunk = dataset->count / num_threads;

    for (int t = 0; t < num_threads; t++)
    {
        thread_data[t].dataset = dataset;
        thread_data[t].start = t * chunk;
        thread_data[t].end = (t == num_threads - 1) ? dataset->count : (t + 1) * chunk;
        thread_data[t].result = 0.0;
        pthread_create(&threads[t], NULL, temporal_thread_func, &thread_data[t]);
    }

    double total_result = 0.0;
    for (int t = 0; t < num_threads; t++)
    {
        pthread_join(threads[t], NULL);
        total_result += thread_data[t].result;
    }
    printf("   Temporal analysis result: %f\n", total_result);
}

void *ml_thread_func(void *arg)
{
    MLThreadData *data = (MLThreadData *)arg;
    double local_score = 0.0;
    for (int i = data->start; i < data->end; i++)
    {
        TrafficRecord *rec = &data->dataset->records[i];
        double pred = 0.3 * rec->traffic_normalized + 0.5 * rec->temp_normalized;
        pred += 0.1 * sin(rec->hour * 0.5) + 0.1 * cos(rec->day_of_week * 0.3);
        local_score += pred;
    }
    data->result = local_score;
    return NULL;
}

void advanced_machine_learning_predictions(TrafficDataset *dataset, int num_threads)
{
    printf("   Performing advanced machine learning predictions...\n");
    pthread_t threads[num_threads];
    MLThreadData thread_data[num_threads];
    int chunk = dataset->count / num_threads;

    for (int t = 0; t < num_threads; t++)
    {
        thread_data[t].dataset = dataset;
        thread_data[t].start = t * chunk;
        thread_data[t].end = (t == num_threads - 1) ? dataset->count : (t + 1) * chunk;
        thread_data[t].result = 0.0;
        pthread_create(&threads[t], NULL, ml_thread_func, &thread_data[t]);
    }

    double total_prediction = 0.0;
    for (int t = 0; t < num_threads; t++)
    {
        pthread_join(threads[t], NULL);
        total_prediction += thread_data[t].result;
    }

    printf("   Machine learning prediction score: %f\n", total_prediction);
}
