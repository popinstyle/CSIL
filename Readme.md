# Code for CSIL framework

Run from the project root in your configured Python environment.

**Task 1–Task 4**

```bash
python codes/task1/run.py --device cuda
python codes/task2/run.py --device cuda
python codes/task3/run.py --device cuda
python codes/task4/run.py --device cuda
```

Results are saved in each task's `results/` folder.

**Interpret**

Prepare data and run training:

```bash
python interpret/training/engine/prepare.py \
  --data-dir outputs/chiral_ddi_6952/task1_multiclass \
  --pairs-dir outputs/chiral_anchor_pairs_expanded \
  --output interpret/training/data/prepared_csil

python interpret/run_training.py \
  --prepared interpret/training/data/prepared_csil \
  --output interpret/results/csil --device cuda
```

Results are saved in `interpret/results/csil/`.
