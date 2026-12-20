# Why Does Behavioral Cloning Need Large Policies?

**OCBench Demonstration Analysis · University of Pennsylvania · 2026**

[Technical Report](https://drive.google.com/file/d/1UDOGvSExyBLmu0uJn-H1f7htQVdslFEo/view?usp=sharing) | [OCBench](https://github.com/seohongpark/ocbench) | [Homepage](https://tangyousen.github.io/)

![Policy capacity versus demonstrations](https://raw.githubusercontent.com/TangYousen/TangYousen/main/m3-capacity.svg)

## Overview

Why do behavioral cloning policies often require large models, even for relatively simple manipulation tasks? We investigate how the structure of expert demonstrations, rather than model capacity alone, affects the ability of a learned policy to generalize.

Our study examines expert motion variation, gripper closure timing, and the availability of multiple valid actions. With more consistent demonstrations, a substantially smaller policy can achieve success rates comparable to a larger model.

The figure summarizes the technical report's closed-loop results. This repository provides the dataset analysis tools and a lightweight offline action-chunk BC baseline for exploring demonstration properties and capacity; the full HT-policy and simulator experiments are described in the report.

## Getting Started

```bash
git clone https://github.com/TangYousen/ocbench-demonstration-analysis.git
cd ocbench-demonstration-analysis
python -m pip install numpy
```

Prepare state-based NPZ demonstration shards using [OCBench](https://github.com/seohongpark/ocbench). Use separate training and validation shards.

## Experiments

### 1. Demonstration statistics

```bash
python audit.py audit train.npz --gripper-index 6 --threshold 0 --success-reward 1
```

Analyze episode lengths, success rates, and gripper-command transitions. Add `--success-only` for statistics on successful demonstrations. Set the gripper threshold and success reward according to the dataset's action and reward conventions.

### 2. Policy capacity

```bash
python train_bc.py train.npz val.npz --width 128 --depth 2 --horizon 25 --steps 1000 --gripper-index 6 --threshold 0 --success-reward 1
python train_bc.py train.npz val.npz --width 512 --depth 2 --horizon 25 --steps 1000 --gripper-index 6 --threshold 0 --success-reward 1
```

Compare model widths using normalized state-action inputs, action-chunk prediction, and a fixed held-out validation set. The baseline measures offline action-prediction error.

### 3. Gripper-event variation

Use `--max-switches N` to restrict training to successful episodes with at most N gripper-command transitions. Compare against the unfiltered successful-episode baseline while holding model capacity, random seed, and training budget constant. Command transitions serve as a proxy for gripper-event variation; compare dataset sizes and lengths when interpreting the results.

### 4. Matched-checkpoint policy gaps

Supply measured closed-loop success rates in a CSV, for example:

```csv
dataset,width,updates,success_rate
Original,1024,2000000,0.296
Original,4096,2000000,0.640
```

```bash
python audit.py gaps results.csv
```

This computes the performance gap between policies at matched checkpoints. The example above, from Table 1 of the report, yields a 34.4 percentage-point gap.

## Repository Structure

| File | Description |
| --- | --- |
| `audit.py` | Demonstration statistics, gripper-event analysis, and matched-checkpoint comparisons |
| `train_bc.py` | Configurable action-chunk BC baseline and offline validation |

## Citation

For the complete experimental methodology, results, and discussion, see [Why Does Behavioral Cloning Need Large Policies?](https://drive.google.com/file/d/1UDOGvSExyBLmu0uJn-H1f7htQVdslFEo/view?usp=sharing). This work uses the public [OCBench benchmark](https://github.com/seohongpark/ocbench).
