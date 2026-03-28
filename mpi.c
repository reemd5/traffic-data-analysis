#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include <stddef.h>

#define MAX_RECORDS 20000000
#define MAX_LINE_LENGTH 256
#define HOURS 24
#define DAYS 7
#define TEMP_BINS 100
#define COMPLEXITY_MULTIPLIER 50

#define printf_rank0(...)        \
    do                           \
    {                            \
        if (rank == 0)           \
            printf(__VA_ARGS__); \
    } while (0)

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

TrafficDataset *load_massive_dataset(const char *filename);
void preprocess_parallel(TrafficDataset *dataset, int rank, int size);
void extreme_statistics_parallel(TrafficDataset *dataset, int rank, int size);
double calculate_complex_statistic(double *data, int n, int depth);
void correlations_parallel(TrafficDataset *dataset, int rank, int size);
void temporal_analysis_parallel(TrafficDataset *dataset, int rank, int size);
void ml_predictions_parallel(TrafficDataset *dataset, int rank, int size);

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Datatype MPI_TrafficRecord;
    {
        int blocklengths[15] = {64, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        MPI_Datatype types[15] = {
            MPI_CHAR, MPI_INT, MPI_FLOAT, MPI_FLOAT, MPI_FLOAT,
            MPI_INT, MPI_INT, MPI_INT, MPI_INT, MPI_INT,
            MPI_INT, MPI_INT, MPI_INT, MPI_FLOAT, MPI_FLOAT};
        MPI_Aint offsets[15] = {
            offsetof(TrafficRecord, date_time),
            offsetof(TrafficRecord, holiday),
            offsetof(TrafficRecord, temp),
            offsetof(TrafficRecord, rain_1h),
            offsetof(TrafficRecord, snow_1h),
            offsetof(TrafficRecord, clouds_all),
            offsetof(TrafficRecord, traffic_volume),
            offsetof(TrafficRecord, hour),
            offsetof(TrafficRecord, day_of_week),
            offsetof(TrafficRecord, month),
            offsetof(TrafficRecord, year),
            offsetof(TrafficRecord, is_weekend),
            offsetof(TrafficRecord, is_congested),
            offsetof(TrafficRecord, temp_normalized),
            offsetof(TrafficRecord, traffic_normalized)};

        MPI_Type_create_struct(15, blocklengths, offsets, types, &MPI_TrafficRecord);
        MPI_Type_commit(&MPI_TrafficRecord);
    }

    double total_start = MPI_Wtime();

    TrafficDataset *dataset = NULL;
    if (rank == 0)
    {
        printf("Loading dataset...\n");
        dataset = load_massive_dataset("massive_traffic_data.csv");

        if (!dataset || dataset->count == 0)
        {
            fprintf(stderr, "Dataset load failed.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    int total_records = (rank == 0 ? dataset->count : 0);
    MPI_Bcast(&total_records, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (total_records == 0)
    {
        MPI_Finalize();
        return 0;
    }

    int base_chunk = total_records / size;
    int remainder = total_records % size;
    int local_count = (rank < remainder ? base_chunk + 1 : base_chunk);

    int *sendcounts = malloc(size * sizeof(int));
    int *displs = malloc(size * sizeof(int));

    for (int i = 0; i < size; i++)
    {
        sendcounts[i] = (i < remainder ? base_chunk + 1 : base_chunk);
        displs[i] = (i == 0 ? 0 : displs[i - 1] + sendcounts[i - 1]);
    }

    TrafficRecord *local_records =
        malloc((local_count ? local_count : 1) * sizeof(TrafficRecord));

    MPI_Scatterv(rank == 0 ? dataset->records : NULL,
                 sendcounts,
                 displs,
                 MPI_TrafficRecord,
                 local_records,
                 local_count,
                 MPI_TrafficRecord,
                 0,
                 MPI_COMM_WORLD);

    TrafficDataset local_dataset = {local_records, local_count};

    preprocess_parallel(&local_dataset, rank, size);

    MPI_Barrier(MPI_COMM_WORLD);
    extreme_statistics_parallel(&local_dataset, rank, size);
    correlations_parallel(&local_dataset, rank, size);
    temporal_analysis_parallel(&local_dataset, rank, size);
    ml_predictions_parallel(&local_dataset, rank, size);

    free(local_records);
    free(sendcounts);
    free(displs);

    if (rank == 0)
    {
        free(dataset->records);
        free(dataset);
    }

    MPI_Type_free(&MPI_TrafficRecord);

    MPI_Barrier(MPI_COMM_WORLD);
    double total_end = MPI_Wtime();

    if (rank == 0)
        printf("MPI Execution Time: %.2f seconds\n", total_end - total_start);

    MPI_Finalize();
    return 0;
}

TrafficDataset *load_massive_dataset(const char *filename)
{
    FILE *file = fopen(filename, "r");
    if (!file)
    {
        printf("Error opening dataset\n");
        return NULL;
    }

    TrafficDataset *dataset = malloc(sizeof(TrafficDataset));
    dataset->records = malloc(MAX_RECORDS * sizeof(TrafficRecord));
    dataset->count = 0;

    char line[MAX_LINE_LENGTH];
    fgets(line, sizeof(line), file);

    while (fgets(line, sizeof(line), file) && dataset->count < MAX_RECORDS)
    {
        TrafficRecord *rec = &dataset->records[dataset->count];
        char *token = strtok(line, ",");
        if (token)
            strncpy(rec->date_time, token, sizeof(rec->date_time) - 1);

        token = strtok(NULL, ",");
        rec->holiday = (token && strcmp(token, "None") != 0) ? 1 : 0;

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
    }

    fclose(file);
    printf("Loaded %d records\n", dataset->count);
    return dataset;
}

void preprocess_parallel(TrafficDataset *dataset, int rank, int size)
{
    for (int pass = 0; pass < COMPLEXITY_MULTIPLIER; pass++)
    {
        double sum_temp = 0.0, sum_traffic = 0.0, sum_temp_sq = 0.0, sum_traffic_sq = 0.0;

        for (int i = 0; i < dataset->count; i++)
        {
            sum_temp += dataset->records[i].temp;
            sum_traffic += dataset->records[i].traffic_volume;
            sum_temp_sq += dataset->records[i].temp * dataset->records[i].temp;
            sum_traffic_sq += dataset->records[i].traffic_volume * dataset->records[i].traffic_volume;
        }

        double global_sum_temp, global_sum_traffic, global_sum_temp_sq, global_sum_traffic_sq;
        MPI_Allreduce(&sum_temp, &global_sum_temp, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&sum_traffic, &global_sum_traffic, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&sum_temp_sq, &global_sum_temp_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(&sum_traffic_sq, &global_sum_traffic_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        int total_count;
        MPI_Allreduce(&dataset->count, &total_count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        double mean_temp = global_sum_temp / total_count;
        double mean_traffic = global_sum_traffic / total_count;
        double std_temp = sqrt(global_sum_temp_sq / total_count - mean_temp * mean_temp);
        double std_traffic = sqrt(global_sum_traffic_sq / total_count - mean_traffic * mean_traffic);

        for (int i = 0; i < dataset->count; i++)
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

        if (rank == 0)
            printf("Preprocessing pass %d/%d done\n", pass + 1, COMPLEXITY_MULTIPLIER);
    }
}

void extreme_statistics_parallel(TrafficDataset *dataset, int rank, int size)
{
    double *local_complex = malloc(dataset->count * sizeof(double));
    for (int i = 0; i < dataset->count; i++)
    {
        double traffic = dataset->records[i].traffic_volume;
        double temp = dataset->records[i].temp;
        local_complex[i] = 0.0;
        for (int j = 0; j < 100; j++)
            local_complex[i] += sin(traffic * j * 0.001) * cos(temp * j * 0.01) * exp(-j * 0.1);
    }

    double local_result = calculate_complex_statistic(local_complex, dataset->count, 5);
    double global_result;
    MPI_Reduce(&local_result, &global_result, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("Extreme statistics result: %f\n", global_result);
    free(local_complex);
}

double calculate_complex_statistic(double *data, int n, int depth)
{
    if (depth <= 0 || n <= 1)
    {
        double sum = 0.0;
        for (int i = 0; i < n; i++)
            sum += data[i];
        return sum / n;
    }
    double *trans = malloc(n * sizeof(double));
    for (int i = 0; i < n; i++)
        trans[i] = sin(data[i]) + cos(data[(i + 1) % n]) + tan(data[(i + 2) % n] * 0.1);
    double result = calculate_complex_statistic(trans, n, depth - 1);
    free(trans);
    return result;
}

void correlations_parallel(TrafficDataset *dataset, int rank, int size)
{
    int num_features = 10;
    int sample_size = dataset->count;

    double **features = malloc(num_features * sizeof(double *));
    for (int i = 0; i < num_features; i++)
        features[i] = malloc(sample_size * sizeof(double));

    for (int i = 0; i < dataset->count; i++)
    {
        TrafficRecord *r = &dataset->records[i];
        features[0][i] = r->traffic_volume;
        features[1][i] = r->temp;
        features[2][i] = r->rain_1h;
        features[3][i] = r->snow_1h;
        features[4][i] = r->clouds_all;
        features[5][i] = r->hour;
        features[6][i] = r->day_of_week;
        features[7][i] = r->month;
        features[8][i] = sin(r->traffic_volume * 0.01) * cos(r->temp * 0.1);
        features[9][i] = exp(-fabs(r->traffic_volume - 3000) * 0.001);
    }

    double *sum_x_local = malloc(num_features * sizeof(double));
    double *sum_x_global = malloc(num_features * sizeof(double));
    double *sum_x2_local = malloc(num_features * sizeof(double));
    double *sum_x2_global = malloc(num_features * sizeof(double));

    for (int i = 0; i < num_features; i++)
    {
        sum_x_local[i] = 0.0;
        sum_x2_local[i] = 0.0;
        for (int j = 0; j < dataset->count; j++)
        {
            sum_x_local[i] += features[i][j];
            sum_x2_local[i] += features[i][j] * features[i][j];
        }
    }

    MPI_Allreduce(sum_x_local, sum_x_global, num_features, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(sum_x2_local, sum_x2_global, num_features, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    printf_rank0("Computing correlations...\n");

    for (int i = 0; i < num_features; i++)
    {
        for (int j = i + 1; j < num_features; j++)
        {
            double sum_xy_local = 0.0;
            for (int k = 0; k < dataset->count; k++)
                sum_xy_local += features[i][k] * features[j][k];

            double sum_xy_global;
            MPI_Allreduce(&sum_xy_local, &sum_xy_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            int total_records;
            MPI_Allreduce(&dataset->count, &total_records, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

            double numerator = total_records * sum_xy_global - sum_x_global[i] * sum_x_global[j];
            double denom = sqrt((total_records * sum_x2_global[i] - sum_x_global[i] * sum_x_global[i]) *
                                (total_records * sum_x2_global[j] - sum_x_global[j] * sum_x_global[j]));

            double correlation = (denom != 0) ? numerator / denom : 0.0;

            if (rank == 0)
                printf("Correlation between feature %d and %d: %.4f\n", i, j, correlation);
        }
    }

    for (int i = 0; i < num_features; i++)
        free(features[i]);
    free(features);
    free(sum_x_local);
    free(sum_x_global);
    free(sum_x2_local);
    free(sum_x2_global);
}

void temporal_analysis_parallel(TrafficDataset *dataset, int rank, int size)
{
    int hours_count[HOURS] = {0};
    double traffic_sum[HOURS] = {0.0};

    for (int i = 0; i < dataset->count; i++)
    {
        int h = dataset->records[i].hour;
        traffic_sum[h] += dataset->records[i].traffic_volume;
        hours_count[h] += 1;
    }

    double global_traffic_sum[HOURS];
    int global_hours_count[HOURS];
    MPI_Reduce(traffic_sum, global_traffic_sum, HOURS, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(hours_count, global_hours_count, HOURS, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        printf("Average traffic per hour:\n");
        for (int h = 0; h < HOURS; h++)
        {
            double avg = (global_hours_count[h] > 0) ? global_traffic_sum[h] / global_hours_count[h] : 0.0;
            printf("Hour %2d: %.2f\n", h, avg);
        }
    }
}

void ml_predictions_parallel(TrafficDataset *dataset, int rank, int size)
{
    int local_congested_count = 0;
    for (int i = 0; i < dataset->count; i++)
    {
        double score = dataset->records[i].traffic_normalized + dataset->records[i].temp_normalized;
        if (score > 1.0)
            local_congested_count++;
    }

    int global_congested_count;
    MPI_Reduce(&local_congested_count, &global_congested_count, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
        printf("ML predicted congested records: %d out of total dataset\n", global_congested_count);
}
