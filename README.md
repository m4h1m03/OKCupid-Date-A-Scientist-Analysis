# OkCupid Date-A-Scientist

A machine learning portfolio project (Codecademy) that uses logistic regression to predict a profile's `sex` from other profile information in about 60,000 OkCupid profiles.

## Question

How well can a person's sex be predicted from their height and other profile columns?

## Results

Test-set results on the same stratified 60/40 split for all three models. Always guessing "male" (the majority class) gives an accuracy of 0.598.

| Model | Accuracy | Recall (female) | Recall (male) |
|---|---|---|---|
| Height only | 0.830 | 0.806 | 0.846 |
| + `body_type` | 0.854 | 0.770 | 0.910 |
| + `body_type` and `orientation` | 0.856 | 0.785 | 0.904 |

- Height is the strongest predictor. Men and women differ by about 5.3 inches on average, and the two groups overlap between roughly 66 and 69 inches.
- Adding `body_type` gives a clear gain (about 2.4 points). The `orientation` gain (about 0.26 points) is within the noise between different splits.
- Adding `body_type` caught more men but missed more women, and `orientation` recovered part of that.

The full analysis, charts and interpretation are in the notebook. A short slide deck summarising the project is in [`presentation/OkCupid-sex-prediction-slides.pdf`](presentation/OkCupid-sex-prediction-slides.pdf).

## Data

The dataset (`profiles.csv`, about 150 MB) is **not included** in this repository because of its size.

It is the OkCupid profile data of 59,946 users published for teaching by Albert Y. Kim and Adriana Escobedo-Land, in "OkCupid Profile Data for Introductory Statistics and Data Science Courses", *Journal of Statistics Education*, 23(2), 2015. According to the authors, OkCupid explicitly gave permission to use the data set. It is available from their GitHub repository: https://github.com/rudeboybert/JSE_OkCupid

**Please note:** the repository currently offers a revised (2021) version, `profiles_revised.csv.zip`, in which `location` and `last_online` are removed and random noise is added to `age`. This project was run on the original `profiles.csv` supplied with the Codecademy project (31 columns). The notebook does not use `location`, `last_online` or the essay text, but because of the noise in `age`, results on the revised file may differ slightly from those reported here.

To run the notebook, unzip the file, rename it to `profiles.csv` and place it in the `OKCupid-Date-A-Scientist-Starter/` folder next to the notebook.

The project brief is on Codecademy (login required).

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Then open `OKCupid-Date-A-Scientist-Starter/date-a-scientist.ipynb` and choose Kernel > Restart & Run All. The notebook was written with Python 3.12.

## Project structure

```
.
├── OKCupid-Date-A-Scientist-Starter/
│   ├── date-a-scientist.ipynb   # analysis, models and conclusions
│   └── profiles.csv             # not in the repo, download separately
├── presentation/
│   └── OkCupid-sex-prediction-slides.pdf   # 6-slide summary
├── requirements.txt
└── README.md
```

## Method in brief

1. Explore and clean `age`, `height` and `income`. Two implausible ages are removed, and heights outside 55-85 inches (assumed to be inches) are removed, which drops 84 of 59,946 profiles in total.
2. Define the target (`sex`: male = 1, female = 0) and measure the baseline.
3. Split into training and test sets (60/40, stratified, `random_state=1`).
4. Fit a logistic regression on height, then add one-hot encoded `body_type` and `orientation`. Height is scaled with a scaler fitted on the training data only.
5. Evaluate with accuracy, confusion matrices, and precision and recall for both classes, and interpret the coefficients.

## Limitations

- The data are self-reported profiles from one platform, and `sex` has only two values in this dataset.
- Results come from a single train/test split, so differences under about 0.4 points are not conclusive.
- The coefficients describe associations in this dataset. They are not causal and say nothing about individuals.
- Sexual orientation is a sensitive attribute. It is used here only because it is in the dataset and carries some signal.

## Possible next steps

Repeat the evaluation over several splits or with cross-validation, tune the model with `GridSearchCV` in a pipeline, add further columns, use the essay text with NLP, and compare other model types. These are listed at the end of the notebook.
