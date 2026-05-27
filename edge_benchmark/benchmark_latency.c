#include <stdio.h>
#include <time.h>
#include <stdlib.h>

// Extern definitions for the exported models
extern double score_xgb(double *input);
extern double score_gdc(double *input);
extern double score_mlp(double *input);

int main() {
    // 100,000 packets is enough to get a stable microsecond average
    long num_packets = 100000; 
    
    // Allocate memory dynamically to prevent stack overflow
    double (*stream)[8] = malloc(num_packets * sizeof(*stream));
    if (stream == NULL) {
        printf("Memory allocation failed!\n");
        return 1;
    }

    // Seed the random number generator
    srand(42);
    
    // Simulate 100,000 network packets (8 features each)
    for(long i=0; i<num_packets; i++) {
        stream[i][0] = 50.0 + (rand() % 50);  // period
        stream[i][1] = 64.0;                  // length
        stream[i][2] = 1.0;                   // queue
        stream[i][3] = 2.0;                   // retries
        stream[i][4] = 10.0 + (rand() % 10);  // delay
        stream[i][5] = 20.0 + (rand() % 20);  // distance
        stream[i][6] = -90.0 + (rand() % 30); // rssi
        stream[i][7] = 40.0 + (rand() % 40);  // lqi
    }

    printf("📡 [Edge Gateway] Booting %ld-Packet Bare-Metal Simulation...\n\n", num_packets);

    // Volatile accumulator forces the CPU to do the math (prevents compiler from skipping it)
    volatile double accumulator = 0.0;

    // ========================================================
    // TEST 1: BASELINE XGBOOST
    // ========================================================
    clock_t start_base = clock();
    for(long i=0; i<num_packets; i++) {
        accumulator += score_xgb(stream[i]);
    }
    clock_t end_base = clock();
    double time_xgb = ((double)(end_base - start_base)) / CLOCKS_PER_SEC;

    // ========================================================
    // TEST 2: GDC PROTOCOL (XGBOOST + RF ADAPTER)
    // ========================================================
    clock_t start_gdc = clock();
    for(long i=0; i<num_packets; i++) {
        double base = score_xgb(stream[i]);
        double adapter = score_gdc(stream[i]);
        double final_pdr = base + adapter;
        
        // C-level clipping (0 to 100%)
        if (final_pdr > 100.0) final_pdr = 100.0;
        if (final_pdr < 0.0) final_pdr = 0.0;
        
        accumulator += final_pdr;
    }
    clock_t end_gdc = clock();
    double time_gdc = ((double)(end_gdc - start_gdc)) / CLOCKS_PER_SEC;

    // ========================================================
    // TEST 3: DEEP LEARNING (MLP) UPPER BOUND
    // ========================================================
    clock_t start_mlp = clock();
    for(long i=0; i<num_packets; i++) {
        accumulator += score_mlp(stream[i]);
    }
    clock_t end_mlp = clock();
    double time_mlp = ((double)(end_mlp - start_mlp)) / CLOCKS_PER_SEC;

    // ========================================================
    // RESULTS & HARDWARE METRICS FOR TABLE IV
    // ========================================================
    double us_per_packet_xgb = (time_xgb / num_packets) * 1000000.0;
    double us_per_packet_gdc = (time_gdc / num_packets) * 1000000.0;
    double us_per_packet_mlp = (time_mlp / num_packets) * 1000000.0;

    printf("==================================================\n");
    printf("⚙️  TABLE IV: BARE-METAL INFERENCE METRICS (ARM 64-bit)\n");
    printf("==================================================\n");
    printf("⏱️  XGBoost Baseline    : %.3f us/packet\n", us_per_packet_xgb);
    printf("⏱️  GDC Protocol (Dual) : %.3f us/packet\n", us_per_packet_gdc);
    printf("⏱️  MLP (Deep Learning) : %.3f us/packet\n", us_per_packet_mlp);
    printf("--------------------------------------------------\n");
    printf("⚠️  GDC Mathematical Overhead vs Baseline : +%.3f microseconds\n", (us_per_packet_gdc - us_per_packet_xgb));
    
    if (us_per_packet_gdc > 0) {
        printf("🚀  GDC Speedup Factor vs MLP Baseline    : %.1fx Faster\n", (us_per_packet_mlp / us_per_packet_gdc));
    }
    printf("==================================================\n");
    
    // Print accumulator so compiler knows we used it
    printf("\n[System Check] Final Accumulator Hash: %.2f\n", accumulator);

    free(stream);
    return 0;
}