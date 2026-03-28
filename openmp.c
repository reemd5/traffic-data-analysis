#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <omp.h> 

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

TrafficDataset *load_massive_dataset(const char *filename);
void computationally_intensive_preprocess(TrafficDataset *dataset);
void extreme_statistical_analysis(TrafficDataset *dataset);
void massively_parallel_correlations(TrafficDataset *dataset);
void complex_temporal_analysis(TrafficDataset *dataset);
void advanced_machine_learning_predictions(TrafficDataset *dataset);
double calculate_complex_statistic(double *data, int n, int depth);

int main()
{
    omp_set_num_threads(2048);
    printf("=== MASSIVE TRAFFIC ANALYSIS - SEQUENTIAL VERSION ===\n");
    printf("This will take SEVERAL MINUTES to complete...\n\n");

    clock_t total_start = clock();

    printf("1. LOADING 20 MILLION RECORDS...\n");
    clock_t load_start = clock();
    TrafficDataset *dataset = load_massive_dataset("massive_traffic_data.csv");
    if (dataset == NULL || dataset->count == 0)
    {
        printf("Failed to load dataset!\n");
        return 1; 
    }
    clock_t load_end = clock();

    printf("2. COMPUTATIONALLY INTENSIVE PREPROCESSING...\n");
    clock_t preprocess_start = clock();
    computationally_intensive_preprocess(dataset);
    clock_t preprocess_end = clock();

    printf("3. EXTREME STATISTICAL ANALYSIS...\n");
    clock_t stats_start = clock();
    extreme_statistical_analysis(dataset);
    clock_t stats_end = clock();

    printf("4. MASSIVE CORRELATION COMPUTATIONS...\n");
    clock_t correlation_start = clock();
    massively_parallel_correlations(dataset);
    clock_t correlation_end = clock();

    printf("5. COMPLEX TEMPORAL PATTERN ANALYSIS...\n");
    clock_t temporal_start = clock();
    complex_temporal_analysis(dataset);
    clock_t temporal_end = clock();

    printf("6. ADVANCED MACHINE LEARNING PREDICTIONS...\n");
    clock_t predict_start = clock();
    advanced_machine_learning_predictions(dataset);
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
        printf("Please run the dataset generator first!\n");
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
        TrafficRecord *record = &dataset->records[dataset->count];

        char *token = strtok(line, ",");
        if (token)
            strncpy(record->date_time, token, sizeof(record->date_time) - 1);

        token = strtok(NULL, ",");
        record->holiday = token && strcmp(token, "None") != 0;

        token = strtok(NULL, ",");          
        record->temp = token ? atof(token) : 0.0; 

        token = strtok(NULL, ","); 
        record->rain_1h = token ? atof(token) : 0.0;

        token = strtok(NULL, ","); 
        record->snow_1h = token ? atof(token) : 0.0;

        token = strtok(NULL, ",");            
        record->clouds_all = token ? atoi(token) : 0; 

        strtok(NULL, ","); 
        strtok(NULL, ","); 

        token = strtok(NULL, "\n"); 
        record->traffic_volume = token ? atoi(token) : 0;

        int y, m, d, h, min, sec; 
        if (sscanf(record->date_time, "%d-%d-%d %d:%d:%d", &y, &m, &d, &h, &min, &sec) == 6)
        {
            record->year = y; 
            record->month = m; 
            record->hour = h; 
            record->day_of_week = (d + m + y) % 7;
            record->is_weekend = (record->day_of_week == 0 || record->day_of_week == 6);
        }

        dataset->count++; 

        if (dataset->count % progress_interval == 0)
        {
            printf("Loading: %d%% (%d records)\r",
                   (dataset->count * 100) / MAX_RECORDS, dataset->count);
            fflush(stdout); 
        }
    }

    fclose(file); 
    printf("\nLoaded %d million records\n", dataset->count / 1000000);
    return dataset;
}

void computationally_intensive_preprocess(TrafficDataset *dataset)
{
    printf("   Starting intensive preprocessing...\n");

    double z_temp;                                                 
    double z_traffic;                                                     
    double congestion_score;                                              
    int j;                                                                

    for (int pass = 0; pass < COMPLEXITY_MULTIPLIER; pass++)
    {
        double sum_temp = 0.0, sum_traffic = 0.0;
        double sum_temp_sq = 0.0, sum_traffic_sq = 0.0;

#pragma omp parallel for reduction(+ : sum_temp, sum_traffic, sum_temp_sq, sum_traffic_sq) 
        for (int i = 0; i < dataset->count; i++)
        {
            sum_temp += dataset->records[i].temp;
            sum_traffic += dataset->records[i].traffic_volume;
            sum_temp_sq += dataset->records[i].temp * dataset->records[i].temp;
            sum_traffic_sq += dataset->records[i].traffic_volume * dataset->records[i].traffic_volume;
        }

        double mean_temp = sum_temp / dataset->count;
        double mean_traffic = sum_traffic / dataset->count;
        double std_temp = sqrt(sum_temp_sq / dataset->count - mean_temp * mean_temp);
        double std_traffic = sqrt(sum_traffic_sq / dataset->count - mean_traffic * mean_traffic);


#pragma omp parallel for private(z_temp, z_traffic, congestion_score, j)
        for (int i = 0; i < dataset->count; i++)
        {
            double z_temp_l = (dataset->records[i].temp - mean_temp) / std_temp;
            double z_traffic_l = (dataset->records[i].traffic_volume - mean_traffic) / std_traffic;

            dataset->records[i].temp_normalized =
                tanh(z_temp_l) + 0.1 * sin(z_temp_l * 10) + 0.05 * cos(z_temp_l * 20);
            dataset->records[i].traffic_normalized =
                tanh(z_traffic_l) + 0.1 * sin(z_traffic_l * 8) + 0.05 * cos(z_traffic_l * 15);

            congestion_score = 0.0;
            for (j = 0; j < 10; j++)
            {
                congestion_score += sin(dataset->records[i].traffic_volume * j * 0.1) *
                                    cos(dataset->records[i].temp * j * 0.01);
            }
            dataset->records[i].is_congested = (congestion_score > 2.0) ? 1 : 0;
        }

        printf("   Preprocessing pass %d/%d completed\n", pass + 1, COMPLEXITY_MULTIPLIER);
    }
}

void extreme_statistical_analysis(TrafficDataset *dataset)
{
    printf("   Performing extreme statistical analysis...\n");

    double *traffic_values = malloc(dataset->count * sizeof(double));
    double *temp_values = malloc(dataset->count * sizeof(double));
    double *complex_features = malloc(dataset->count * sizeof(double));

#pragma omp parallel for                                             
    for (int i = 0; i < dataset->count; i++)
    {
        traffic_values[i] = dataset->records[i].traffic_volume;
        temp_values[i] = dataset->records[i].temp;

        complex_features[i] = 0.0;
        for (int j = 0; j < 100; j++)
        {
            complex_features[i] +=
                sin(traffic_values[i] * j * 0.001) * 
                cos(temp_values[i] * j * 0.01) *     
                exp(-j * 0.1);                      
        }
    }

#pragma omp parallel for 
    for (int iteration = 0; iteration < COMPLEXITY_MULTIPLIER; iteration++)
    {
        double result = calculate_complex_statistic(complex_features, dataset->count, 5);
#pragma omp critical                                                         
        {
            printf("   Statistical iteration %d: result = %f\n", iteration, result);
        }
    }

    free(traffic_values);
    free(temp_values);
    free(complex_features);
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

    double *transformed = malloc(n * sizeof(double));

    for (int i = 0; i < n; i++)
    {
        transformed[i] = sin(data[i]) +               
                         cos(data[(i + 1) % n]) +     
                         tan(data[(i + 2) % n] * 0.1); 
    }

    double result = calculate_complex_statistic(transformed, n, depth - 1);

    free(transformed);

    return result; 
}

void massively_parallel_correlations(TrafficDataset *dataset)
{
    printf("   Computing massive correlation matrix...\n");

    int num_features = 10;                  
    int sample_size = dataset->count / 100; 

    double **features = malloc(num_features * sizeof(double *));
    for (int i = 0; i < num_features; i++)
    {
        features[i] = malloc(sample_size * sizeof(double));
    }

#pragma omp parallel for                                         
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

    int correlation_count = 0;
    for (int iter = 0; iter < COMPLEXITY_MULTIPLIER; iter++)
    {
        for (int i = 0; i < num_features; i++)
        {
            for (int j = i + 1; j < num_features; j++)
            {
                double sum_x = 0.0, sum_y = 0.0, sum_xy = 0.0;
                double sum_x2 = 0.0, sum_y2 = 0.0;

#pragma omp parallel for reduction(+ : sum_x, sum_y, sum_xy, sum_x2, sum_y2) 
                for (int k = 0; k < sample_size; k++)
                {
                    sum_x += features[i][k];                  
                    sum_y += features[j][k];               
                    sum_xy += features[i][k] * features[j][k];
                    sum_x2 += features[i][k] * features[i][k]; 
                    sum_y2 += features[j][k] * features[j][k]; 
                }

                double numerator = sample_size * sum_xy - sum_x * sum_y;
                double denominator = sqrt((sample_size * sum_x2 - sum_x * sum_x) *
                                          (sample_size * sum_y2 - sum_y * sum_y));

                if (denominator != 0)
                {
                    double correlation = numerator / denominator;
#pragma omp atomic                  
                    correlation_count++; 
                }
            }
        }
        printf("   Correlation iteration %d: %d pairs computed\n", iter, correlation_count);
    }

    for (int i = 0; i < num_features; i++)
    {
        free(features[i]); 
    }
    free(features);
}

void complex_temporal_analysis(TrafficDataset *dataset)
{
    printf("   Performing complex temporal pattern analysis...\n");

    int ****temporal_cube = malloc(HOURS * sizeof(int ***));
    double ****traffic_cube = malloc(HOURS * sizeof(double ***));

    for (int h = 0; h < HOURS; h++)
    {
        temporal_cube[h] = malloc(DAYS * sizeof(int **));
        traffic_cube[h] = malloc(DAYS * sizeof(double **));
        for (int d = 0; d < DAYS; d++)
        {
            temporal_cube[h][d] = malloc(MONTHS * sizeof(int *));
            traffic_cube[h][d] = malloc(MONTHS * sizeof(double *));
            for (int m = 0; m < MONTHS; m++)
            {
                temporal_cube[h][d][m] = malloc(YEARS * sizeof(int));
                traffic_cube[h][d][m] = malloc(YEARS * sizeof(double));
                for (int y = 0; y < YEARS; y++)
                {
                    temporal_cube[h][d][m][y] = 0;  
                    traffic_cube[h][d][m][y] = 0.0;
                }
            }
        }
    }

#pragma omp parallel for 
    for (int i = 0; i < dataset->count; i++)
    {
        TrafficRecord *rec = &dataset->records[i];
        int h = rec->hour;      
        int d = rec->day_of_week;
        int m = rec->month - 1;  
        int y = rec->year - 2012; 

        if (h >= 0 && h < HOURS && d >= 0 && d < DAYS && m >= 0 && m < MONTHS && y >= 0 && y < YEARS)
        {
#pragma omp atomic                                                         
            temporal_cube[h][d][m][y]++;                                    
#pragma omp atomic                                                        
            traffic_cube[h][d][m][y] += rec->traffic_volume;                 
        }
    }

    for (int iter = 0; iter < COMPLEXITY_MULTIPLIER / 2; iter++)
    {
        double total_pattern_strength = 0.0; 

#pragma omp parallel for collapse(3) reduction(+ : total_pattern_strength)
        for (int h1 = 0; h1 < HOURS; h1++)
        {
            for (int d1 = 0; d1 < DAYS; d1++)
            {
                for (int m1 = 0; m1 < MONTHS; m1++)
                { 
                    for (int h2 = 0; h2 < HOURS; h2++)
                    { 
                        for (int d2 = 0; d2 < DAYS; d2++)
                        {
                            for (int m2 = 0; m2 < MONTHS; m2++)
                            { 
                                double pattern_corr = 0.0;
                                for (int y = 0; y < YEARS; y++)
                                {
                                    double val1 = temporal_cube[h1][d1][m1][y] > 0 ? traffic_cube[h1][d1][m1][y] / temporal_cube[h1][d1][m1][y] : 0;
                                    double val2 = temporal_cube[h2][d2][m2][y] > 0 ? traffic_cube[h2][d2][m2][y] / temporal_cube[h2][d2][m2][y] : 0;
                                    pattern_corr += val1 * val2;
                                }
                                total_pattern_strength += fabs(pattern_corr);
                            }
                        }
                    }
                }
            }
        }

        printf("   Temporal iteration %d: pattern strength = %f\n", iter, total_pattern_strength);
    }

    for (int h = 0; h < HOURS; h++)
    {
        for (int d = 0; d < DAYS; d++)
        {
            for (int m = 0; m < MONTHS; m++)
            {
                free(temporal_cube[h][d][m]);
                free(traffic_cube[h][d][m]);
            }
            free(temporal_cube[h][d]); 
            free(traffic_cube[h][d]);
        }
        free(temporal_cube[h]); 
        free(traffic_cube[h]);
    }
    free(temporal_cube); 
    free(traffic_cube);
}

void advanced_machine_learning_predictions(TrafficDataset *dataset)
{
    printf("   Running advanced ML predictions...\n");

    int training_size = dataset->count / 10; 
    int batch_size = 100;                   
    int epochs = 5;                         

    for (int epoch = 0; epoch < epochs; epoch++)
    {
        printf("   Epoch %d/%d\n", epoch + 1, epochs);
        double total_loss = 0.0;

        for (int batch = 0; batch < training_size / batch_size; batch++)
        {
            if (batch % 100 == 0)
            {
                printf("     Batch %d/%d\r", batch, training_size / batch_size);
                fflush(stdout);
            }

            int start = batch * batch_size;
            int end = (batch + 1) * batch_size;
            if (end > training_size)
                end = training_size;

#pragma omp parallel for reduction(+ : total_loss)
            for (int i = start; i < end; i++)
            {
                TrafficRecord *rec = &dataset->records[i];

                double hidden1[20];
                double hidden2[10];
                double output;

                for (int j = 0; j < 20; j++)
                {
                    hidden1[j] = tanh(rec->traffic_volume * 0.001 + rec->temp * 0.01);
                }

                for (int j = 0; j < 10; j++)
                {
                    hidden2[j] = 0.0;
                    for (int k = 0; k < 20; k++)
                    {
                        hidden2[j] += hidden1[k] * 0.1;
                    }
                    hidden2[j] = tanh(hidden2[j]);
                }

                output = 0.0;
                for (int j = 0; j < 10; j++)
                {
                    output += hidden2[j] * 0.1; 
                }

                double expected = rec->is_congested ? 1.0 : 0.0;
                total_loss += (output - expected) * (output - expected);
            }
        }

        printf("   ML Epoch %d: Average Loss = %f\n", epoch, total_loss / training_size);
    }
}
