// generate_massive_dataset.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MEGA_RECORDS 20 // 20 million records ~ 2GB dataset
#define RECORDS_PER_MEGA 1000000
#define TOTAL_RECORDS (MEGA_RECORDS * RECORDS_PER_MEGA)

void generate_massive_dataset()
{
    printf("Generating MASSIVE traffic dataset: %d MILLION records\n", MEGA_RECORDS);
    printf("Estimated size: ~%.2f GB\n", (TOTAL_RECORDS * 256.0) / (1024 * 1024 * 1024));

    FILE *file = fopen("massive_traffic_data.csv", "w");
    if (!file)
    {
        printf("Error creating file!\n");
        return;
    }

    // Write header
    fprintf(file, "date_time,holiday,temp,rain_1h,snow_1h,clouds_all,weather_main,weather_description,traffic_volume\n");

    time_t start_time = time(NULL);
    int progress_interval = TOTAL_RECORDS / 100;

    for (int i = 0; i < TOTAL_RECORDS; i++)
    {
        // Generate realistic traffic data with patterns
        int year = 2012 + (i / (RECORDS_PER_MEGA * 12)); // Span multiple years
        int month = (i / (RECORDS_PER_MEGA)) % 12 + 1;
        int day = (i / 30000) % 28 + 1;
        int hour = i % 24;
        int minute = (i * 7) % 60;

        // Create datetime
        fprintf(file, "%d-%02d-%02d %02d:%02d:00,", year, month, day, hour, minute);

        // Holiday (rare)
        fprintf(file, "%s,", (month == 12 && day == 25) ? "Christmas Day" : "None");

        // Temperature with seasonal patterns
        float base_temp = 15.0;
        float seasonal_var = 15.0 * sin(month * 0.52); // ~π/6
        float daily_var = 10.0 * sin(hour * 0.26);     // ~π/12
        float temp = base_temp + seasonal_var + daily_var + (rand() % 100 - 50) * 0.1;
        fprintf(file, "%.1f,", temp);

        // Precipitation
        float rain = (rand() % 1000 < 50) ? (rand() % 100) * 0.1 : 0.0;
        float snow = (temp < 0 && rand() % 1000 < 20) ? (rand() % 50) * 0.1 : 0.0;
        fprintf(file, "%.1f,%.1f,", rain, snow);

        // Clouds
        int clouds = rand() % 101;
        fprintf(file, "%d,", clouds);

        // Weather conditions
        const char *weather_types[] = {"Clear", "Clouds", "Rain", "Snow", "Fog"};
        int weather_idx = rand() % 5;
        fprintf(file, "%s,", weather_types[weather_idx]);
        fprintf(file, "%s_desc,", weather_types[weather_idx]);

        // Traffic volume - COMPLEX PATTERN (computationally intensive to analyze)
        int base_traffic = 2000;

        // Rush hour patterns
        int rush_hour_boost = 0;
        if ((hour >= 7 && hour <= 9) || (hour >= 16 && hour <= 18))
        {
            rush_hour_boost = 3000;
        }

        // Day of week patterns
        int day_of_week = (i / 24000) % 7;
        int weekday_boost = (day_of_week >= 1 && day_of_week <= 4) ? 1000 : 0;

        // Seasonal patterns
        int seasonal_boost = (month >= 4 && month <= 9) ? 500 : 0;

        // Weather impact
        int weather_impact = (weather_idx == 2 || weather_idx == 3) ? -800 : 0;

        // Random noise
        int noise = rand() % 801 - 400;

        // Special events
        int event_boost = (rand() % 10000 < 10) ? 2000 : 0;

        int traffic_volume = base_traffic + rush_hour_boost + weekday_boost +
                             seasonal_boost + weather_impact + noise + event_boost;

        // Ensure realistic bounds
        if (traffic_volume < 100)
            traffic_volume = 100;
        if (traffic_volume > 8000)
            traffic_volume = 8000;

        fprintf(file, "%d\n", traffic_volume);

        // Progress indicator
        if (i % progress_interval == 0)
        {
            double progress = (i * 100.0) / TOTAL_RECORDS;
            time_t current_time = time(NULL);
            double elapsed = difftime(current_time, start_time);
            double estimated_total = elapsed * 100.0 / progress;
            printf("Progress: %.1f%% - Elapsed: %.0fs - Estimated total: %.0fs\r",
                   progress, elapsed, estimated_total);
            fflush(stdout);
        }
    }

    fclose(file);
    printf("\nDataset generation completed! %d records written.\n", TOTAL_RECORDS);
}

int main()
{
    srand(time(NULL));
    generate_massive_dataset();
    return 0;
}