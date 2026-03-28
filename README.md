# Traffic Data Analysis

High-performance traffic data analysis in C using sequential, Pthreads, OpenMP, MPI, and CUDA implementations.

## Overview

This project compares multiple parallel programming approaches on the same large-scale traffic analysis workload. It includes:

- `sequential.c` for the baseline single-threaded implementation
- `pthreads.c` for POSIX threads
- `openmp.c` for shared-memory parallelism with OpenMP
- `mpi.c` for distributed-memory execution with MPI
- `cuda.cu` for GPU acceleration with CUDA
- `dataset.c` to generate the large CSV dataset used by the programs

The generated dataset simulates millions of traffic records with weather, time, and congestion-related features.

## Files

- `dataset.c`: Generates `massive_traffic_data.csv`
- `sequential.c`: Sequential benchmark
- `pthreads.c`: Multithreaded CPU benchmark
- `openmp.c`: OpenMP benchmark
- `mpi.c`: MPI benchmark
- `cuda.cu`: CUDA benchmark

## Dataset

The project uses a generated file named `massive_traffic_data.csv`. Because it is very large, it is better to regenerate it locally instead of committing it to GitHub.

