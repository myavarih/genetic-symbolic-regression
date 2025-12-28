# genetic-symbolic-regression

## Quick start

Generate a dataset:

```bash
python scripts/generate_dataset.py
```

Run the GP search:

```bash
python -m src.main --data data/nguyen1.csv --population 200 --generations 50 --max-depth 4
```

Save a plot of target vs prediction:

```bash
python -m src.main --data data/nguyen1.csv --plot-out docs/plots/nguyen1_fit.png
```

Use the postfix (bottom-up) evaluator:

```bash
python -m src.main --data data/nguyen1.csv --eval-method postfix
```

Log best loss per generation:

```bash
python -m src.main --data data/nguyen1.csv --log-out docs/results/nguyen1_log.csv
```

Run experiments:

```bash
python scripts/experiment_population.py --data data/nguyen1.csv --plot-out docs/plots/nguyen1_population.png
python scripts/experiment_operator_removal.py --data data/nguyen1.csv --plot-out docs/plots/nguyen1_operator_removal.png
```
