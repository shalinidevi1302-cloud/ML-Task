# Reinforcement Learning-Based Competitive Pricing Optimization

Two fictional food delivery platforms, **SwiftBite** and **ValueEats**, learn what delivery fee to charge using Q-learning. All market values are assumed for simulation.

## Files
| File | Purpose |
|---|---|
| `pricing_rl.py` | Demand model, market simulator, Q-learning and evaluation |
| `learning_curves.png` | Fee and profit during training (created by the script) |
| `RL_Pricing_Report.docx` | Project report |

## Requirements
Python 3 with `numpy` and `matplotlib`.

## How to run
```
python -m pip install numpy matplotlib
python pricing_rl.py
```

## Method
- **Actions:** delivery fee of Rs 0 to 60, in steps of 10
- **Demand:** multinomial logit model
- **State:** both fees of the previous day
- **Reward:** daily profit
- **Settings:** learning rate 0.1, discount factor 0.95, 500,000 days per run, 10 runs

## Results
| Strategy | Fees (A, B) | Profit A (Rs) | Profit B (Rs) |
|---|---|---|---|
| One-day Nash equilibrium | 30, 30 | 24,192 | 1,392 |
| Learned by Q-learning | 40, 40 | 39,724 | 16,225 |
| Highest combined profit | 40, 50 | 58,284 | 5,420 |

Both agents learned Rs 40. The result depends on the discount factor and holds only for this assumed market.
