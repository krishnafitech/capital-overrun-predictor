# Changelog

## 0.2.0

- Holdout accuracy is now the average over 20 repeated splits, shown with the lowest and highest. One split of 10 projects gave anything from 70 to 100 percent on the same file.
- Two simpler checks are scored on the same held-out projects: always guessing the more common outcome, and the rule that EAC is above budget by more than the tolerance. The summary says whether the model beats both.
- Why: on synthetic portfolios with a known answer, the model ranked 200 open projects worse than the EAC ratio alone with 20 completed projects, level with it at 40, and ahead from about 80.
- New option `--repeats`. Two new tests.

## 0.1.0

- First version.
