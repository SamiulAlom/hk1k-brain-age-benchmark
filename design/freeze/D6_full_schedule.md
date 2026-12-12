# D6 (registered 2026-12-04, after the Dev cross-fit 07a, before any full-schedule refit and before any T signal): full-schedule refits of the scratch networks

Deviation D6 of `analysis_plan.md` section 10. Kept here until notebook 07b ends (it pins the plan hash), then copied verbatim into section 10. Approved by the human on 2026-12-04 ("Yes, refit them"; decision 019).

- **What was seen first:** under 6.3 (refits stop at the search's best pass) the development error of some scratch networks rose sharply on fresh folds: A4b 0.497 to 0.866 y, A9 0.501 to 0.772 y. Their validation curves move by 0.2-0.7 y between neighbouring passes, and the stop falls where the learning rate is still high.
- **Change:** A4b, A5, A6, A8, A8-Seq and A9 are refitted for the full registered schedule (30 passes, the family cap), with their selected trial rows unchanged and no early stopping, in the cross-fit and in the final fits. A9 falls back on the refitted A5.
- **Unchanged:** every trial row, the schedule horizon, seeds, folds, fallbacks, candidate sets, tie rule, contrasts and statistics. Feature arms and both A7 encoders are not affected (the fine-tunes already run their full 3 passes).
- **Used whatever it shows:** the D6 predictions replace the 07a predictions of these six arms in every selection, stack and final fit, better or worse. No further change to these arms' training is made after this.
- **Reported:** the development errors under both rules go in the supplement, and the paper says the change was made after seeing development results and before the test set was opened.
