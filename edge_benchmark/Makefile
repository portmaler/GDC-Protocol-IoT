# Compiler settings
CC = gcc
CFLAGS = -O1 -Wall -Wextra
MATH = -lm

# The generated machine learning models
MODELS = generated_models/xgb_baseline.c \
         generated_models/gdc_rf_adapter.c \
         generated_models/mlp_baseline.c

# Build rules
all: run_latency run_accuracy

run_latency: benchmark_latency.c $(MODELS)
	@echo "Compiling Latency Benchmark (Execution Speed)..."
	$(CC) $(CFLAGS) -o run_latency benchmark_latency.c $(MODELS) $(MATH)

run_accuracy: benchmark_accuracy.c $(MODELS)
	@echo "Compiling Accuracy Benchmark (Mean Absolute Error)..."
	$(CC) $(CFLAGS) -o run_accuracy benchmark_accuracy.c $(MODELS) $(MATH)

clean:
	rm -f run_latency run_accuracy
	@echo "Cleaned build executables."