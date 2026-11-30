# How Training a Model on New Information Affects Its Ability to Retain Previously Learned Knowledge

**Author:** Zuzanna Niemira (Student ID: 75796)  
**Course:** Architecture of Computers, Group 1 — Vistula University  
**Date:** November 2026  

## Overview
This repository contains the experimental implementation accompanying the research letter evaluating **catastrophic forgetting** in sequential neural network training. Using PyTorch and the **Avalanche** continual learning library (`avalanche-lib v0.6.0`), four training strategies are compared across three binary visual classification tasks of increasing difficulty derived from **Split-CIFAR-10**, tested under four distinct task ordering permutations (`1→2→3`, `3→2→1`, `2→1→3`, `2→3→1`).

## Repository Structure
* `Continual_Learning_Research.ipynb` — Complete Google Colab notebook containing dataset setup, strategy implementations (`Naive`, `Replay`, `EWC` single-head & multi-head ablation, and `PNNStrategy`), evaluation metrics (A<sub>avg</sub>, F<sub>avg</sub>), execution timing, and disk/RAM profiling.

## Experimental Setup
* **Environment:** Google Colaboratory (`NVIDIA T4 GPU`, 16 GB VRAM), Python 3, PyTorch, `avalanche-lib==0.6.0`
* **Benchmark:** Split-CIFAR-10 (3 binary tasks, 10,000 train / 2,000 test images per task):
  * **Task 1 (Easy):** Airplane vs. Frog
  * **Task 2 (Medium):** Automobile vs. Ship
  * **Task 3 (Hard):** Dog vs. Cat
* **Shared Hyperparameters:** `SimpleCNN` backbone (for `Naive`, `Replay`, `EWC`), `Adam` optimizer (`lr = 0.001`), mini-batch size `64`, `3` epochs per task, fixed random seed `42`.

## Summary of Key Results

| Strategy | Configuration | Final Avg. Accuracy (A<sub>avg</sub>) | Avg. Forgetting (F<sub>avg</sub>) | Serialized Disk Size | Auxiliary Runtime RAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Naive`** | Single-Head Baseline | `20.72% – 31.62%` | `75.60% – 93.30%` | `1,053.2 KB` | `0.0 MB` |
| **`Replay`** | `mem_size = 200` | `39.83% – 49.47%` | `43.48% – 54.15%` | `1,053.2 KB` | `~2.4 MB` (image buffer) |
| **`EWC` (Default)** | λ = 0.4, Single-Head | `20.72% – 31.62%` | `75.60% – 93.30%` | `1,053.2 KB` | `~2.1 MB` (Fisher + θ<sup>*</sup>) |
| **`EWC` (Ablation 1)** | λ = 1000, Single-Head | `20.72% – 31.62%` | `75.60% – 93.30%` | `1,053.2 KB` | `~2.1 MB` (Fisher + θ<sup>*</sup>) |
| **`EWC` (Ablation 2)** | λ = 1000, Multi-Head | `81.07% – 85.15%` | `0.85% – 1.90%` | `1,067.5 KB` | `~2.1 MB` (Fisher + θ<sup>*</sup>) |
| **`PNNStrategy`** | Multi-Column + Lateral | `74.80% – 78.92%` | `0.00%` | `9,890.5 KB` | Active multi-column graph |

## How to Run
1. Open `Continual_Learning_Research.ipynb` directly in **Google Colab** (select **Runtime → Change runtime type → T4 GPU**).
2. Install the required dependency in the first cell:
   ```bash
   pip install -q avalanche-lib==0.6.0
