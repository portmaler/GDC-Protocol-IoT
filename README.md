# Geometric Drift Correction (GDC) Protocol for Green IoT Networks

This repository contains the official implementation and hardware profiling scripts for the paper: **"Geometric Drift Correction for Power-Induced Covariate Shift in Green IoT Networks."**

## Overview
Dropping the transmission power of IoT edge nodes extends battery life but triggers a severe covariate shift that destroys the accuracy of static predictive models. The GDC Protocol resolves this "Power Asymmetry Trap" by utilizing a Wasserstein distance trigger and a lightweight Random Forest residual adapter. 

This repository allows researchers to independently reproduce the data preprocessing, the empirical KS-tests, the performance metrics (Table III), and the hardware overhead benchmarks (Table IV) presented in the paper.

## Installation & Requirements
To ensure reproducibility, please use Python 3.9+ and install the required dependencies:
```bash
pip install -r requirements.txt