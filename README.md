# Predicting Pipe Pressure Drop: Machine Learning vs. the Darcy-Weisbach Equation

Can a machine learning model estimate pressure drop in a pipe from basic flow measurements, and when should an engineer trust it over the physics formula?

The full analysis is in [`notebooks/pipe_pressure_drop_ml_project.ipynb`](notebooks/pipe_pressure_drop_ml_project.ipynb), with outputs saved so you can read it on GitHub without running it.

## Background

Engineers size pumps for water, oil and cooling systems using the pressure drop in the pipe. The standard method is the Darcy-Weisbach equation, which needs a friction factor. This project compares four approaches:

| Model | What it predicts |
|---|---|
| Physics (Darcy-Weisbach + Swamee-Jain) | Baseline formula, no training |
| Linear Regression | Pressure drop directly (log-log) |
| Random Forest | Pressure drop directly (log-log) |
| Neural Network (MLP) | Pressure drop directly (log-log), two hidden layers of 64 units |
| Hybrid | ML predicts only the friction factor; the physics formula gives the pressure drop |

## Data

The dataset is **simulated**: 3,000 pipe scenarios generated from fluid mechanics equations, with about 3% random sensor noise added. Inputs are velocity, diameter, length, fluid density, viscosity and wall roughness. The target is pressure drop in Pa. After removing the top 0.5% of pressure drops, 2,985 rows remain, split 80/20 into train and test sets.

To use real measurements, replace the generator cell with `pd.read_csv("your_file.csv")`.

## Results (test set, n = 597)

| Model | R² | MAE (Pa) | MAPE (%) |
|---|---|---|---|
| Physics (Darcy-Weisbach) | 0.999 | 2,380 | 2.4 |
| Linear Regression | 0.923 | 15,568 | 12.1 |
| Random Forest | 0.858 | 22,982 | 23.3 |
| Neural Network (MLP) | 0.896 | 17,488 | 15.5 |
| Hybrid (ML friction factor + physics) | 0.998 | 2,911 | 2.9 |

Error by flow regime (MAPE %):

| Model | Laminar | Turbulent |
|---|---|---|
| Physics | 2.5 | 2.4 |
| Linear Regression | 36.8 | 9.5 |
| Random Forest | 48.6 | 20.6 |
| Neural Network (MLP) | 38.6 | 13.0 |
| Hybrid | 3.5 | 2.8 |

The success criteria were R² > 0.95 and MAPE < 10%. Physics and the hybrid model meet them. Linear regression and the Random Forest do not.

## Key findings

- The Random Forest that predicts pressure drop directly is the least accurate. Velocity, diameter and length drive most of its importance (57%, 21% and 19%), which matches the physics.
- Linear regression captures the overall trend but struggles in laminar flow, where the friction law changes.
- A neural network trained directly on the log inputs (MAPE 15.5%) beats the Random Forest but not Linear Regression, and it misses the 10% MAPE target. Flexibility alone did not solve the problem here.
- The hybrid model nearly matches the physics formula. Giving ML physics-based inputs works much better than asking it to learn pressure drop from raw values.

## Limitations

**The benchmark is circular.** The data are generated with the same Swamee-Jain equation used as the physics baseline. The physics formula's near-perfect score is therefore largely built in, and only the 3% noise limits it. These results show how the methods behave on this synthetic data. They do not show that ML beats physics on real pipes.

Other limitations:
- Only 58 laminar rows fall in the test set, so laminar error estimates are noisy.
- The top 0.5% of pressure drops were removed before splitting, so the highest-pressure cases are never tested.
- Single-phase, straight, circular pipes only. No bends, valves, fittings or temperature effects.
- Accuracy outside the training ranges is not guaranteed.

## Recommendations

- Use the physics formula when fluid properties and roughness are known.
- Consider a hybrid model when friction behavior is uncertain, such as aged pipes of unknown roughness, and measured data are available.
- Validate on real lab or plant data before any deployment.

## Next steps

- Test on real experimental data.
- Try gradient boosting or a neural network.
- Add minor losses from fittings.
- Handle the 2,300 to 4,000 Reynolds number transition zone, where the Swamee-Jain equation is less reliable.

## How to run

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook notebooks/pipe_pressure_drop_ml_project.ipynb
```

Run all cells. The random seed is fixed at 42, so results are repeatable.

## Author

Maleeha Zaheer
