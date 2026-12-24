# Heart failure tree ensembles

Can a group of decision trees predict heart disease better than one? We wrote the trees and three ways of combining them in NumPy, then compared them on 918 patients.

| Model | Accuracy | F1 score |
|---|---|---|
| One decision tree | 83.2% | 0.843 |
| Random forest | 84.2% | 0.857 |
| Boosting | 85.3% | 0.862 |
| Bagging | **86.4%** | **0.874** |

These are the results on 184 patients the models had never seen. Every group beat the single tree. The gaps are only a few patients wide, so don't read much into the order of the top three.

This is a course project, not a medical tool.

## Run it

Install NumPy, pandas, scikit-learn, Matplotlib, seaborn and Jupyter, then open `exp.ipynb`. The data is in `data/heart.csv`, and the models are in `classes`.

## Made by

Badr Elsayed and Abdelrahman Amgad, for a pattern recognition course at Alexandria University.
