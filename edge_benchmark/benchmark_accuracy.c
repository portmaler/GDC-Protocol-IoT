#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Extern definitions for the exported models
extern double score_xgb(double *input);
extern double score_gdc(double *input);
extern double score_mlp(double *input);

int main() {
    FILE *file = fopen("test_stream.csv", "r");
    if (file == NULL) {
        printf("❌ Error: Could not open test_stream.csv. Did you run the python exporter?\n");
        return 1;
    }

    int count = 0;
    double mae_xgb = 0.0;
    double mae_gdc = 0.0;
    double mae_mlp = 0.0;
    
    double f[8]; // Feature array
    double y_true; // True PDR label

    printf("📡 [Edge Gateway] Evaluating Model Accuracy in Bare-Metal C...\n\n");

    // Read the CSV line by line (9 comma-separated floats)
    while (fscanf(file, "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", 
           &f[0], &f[1], &f[2], &f[3], &f[4], &f[5], &f[6], &f[7], &y_true) == 9) {
        
        // 1. Evaluate XGBoost Baseline
        double pred_xgb = score_xgb(f);
        mae_xgb += fabs(y_true - pred_xgb);

        // 2. Evaluate GDC Protocol
        double pred_gdc = pred_xgb + score_gdc(f);
        // Apply physical boundaries
        if (pred_gdc > 100.0) pred_gdc = 100.0;
        if (pred_gdc < 0.0) pred_gdc = 0.0;
        mae_gdc += fabs(y_true - pred_gdc);

        // 3. Evaluate MLP
        double pred_mlp = score_mlp(f);
        mae_mlp += fabs(y_true - pred_mlp);

        count++;
    }

    fclose(file);

    if (count == 0) {
        printf("❌ Error: No data read from CSV.\n");
        return 1;
    }

    // Calculate final Mean Absolute Error (MAE)
    mae_xgb /= count;
    mae_gdc /= count;
    mae_mlp /= count;

    printf("==================================================\n");
    printf("📊 C-CODE PERFORMANCE METRICS (Target Domain)\n");
    printf("==================================================\n");
    printf("Tested Packets : %d\n", count);
    printf("--------------------------------------------------\n");
    printf("🎯 XGBoost Baseline MAE  : %.2f %%\n", mae_xgb);
    printf("🎯 GDC Protocol MAE      : %.2f %%\n", mae_gdc);
    printf("🎯 MLP (Deep Learning)   : %.2f %%\n", mae_mlp);
    printf("==================================================\n");
    printf("✅ If these MAE values match Table III, cross-language fidelity is proven!\n");

    return 0;
}