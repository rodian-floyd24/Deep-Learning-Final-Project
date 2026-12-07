# 2. Literature Review

## 2.1 Research focus and connection to the completed data analysis

This project examines whether a feedforward neural network improves the prediction of **positive observed building-claim payments** in Florida’s National Flood Insurance Program (NFIP) records relative to a conventional regression benchmark. The target is expressed in constant 2025 dollars. It is conditional payment severity, rather than claim frequency, flood probability, total economic damage, or an insurance premium.

Section 1 established a cohort of **153,051 records**, with 98,832 training observations from 2000–2018, 7,805 validation observations from 2019–2020, and 46,414 test observations from 2021–2023. Training payments have a mean of approximately **\$52,314**, a median of **\$19,818**, and substantial concentration: the largest 10% account for **50.91% of paid dollars**. These findings motivate flexible regression and explicit assessment of large-payment errors. They do not, by themselves, establish a conditional probability distribution or demonstrate that deep learning will outperform simpler models.

The following focused review connects five studies to this prediction problem: direct NFIP modeling, actuarial severity networks, and neural architectures for tabular data.

## 2.2 Prior work on flood payments and insurance severity

**Direct NFIP modeling.** Salas, Saha, and Ravela (2023) compared XGBoost, Gaussian processes, and conditional generative adversarial networks using NFIP claims. XGBoost performed best overall in 11 counties selected for high claim counts. The authors’ preprint describes 30 repeated 70/30 splits per county and reports claim-level root mean squared error (RMSE) divided by the standard deviation of observed building payments. Only XGBoost went forward to the shifting- and expanding-window experiments. The separate coastal result of $R^2=0.807$ measures agreement between fitted payment distributions after bias correction. It cannot serve as a target for individual-payment accuracy in Florida. [1, published abstract](https://pubmed.ncbi.nlm.nih.gov/37806269/) · [1, author preprint, Eq. 19 and §§6.1–6.4](https://arxiv.org/html/2212.08660v1#S6.SS1)

**Actuarial neural benchmarks.** Holvoet, Antonio, and Henckaerts (2025) compared generalized linear models (GLMs), boosted trees, feedforward networks, and combined actuarial neural networks (CANNs) across four motor-liability portfolios. Their severity response was the average amount per claim for each policyholder with claims. Claim count supplied the weight in the Gamma deviance. In the fixed CANN, the neural adjustment acts on the log scale and multiplies the conventional severity prediction by a positive factor. The manuscript’s §4.5 favors a GLM-based CANN for France, yet Table 12 reports lower deviance for ordinary boosting than for either GLM-based CANN on five of six French test folds. The pairwise tests on the first fold could not distinguish boosting from a fixed boosting-based CANN. [2, author manuscript, Eqs. 2 and 4 and Tables 12–13](https://arxiv.org/pdf/2310.12671v4#page=44)

**Distributional severity networks.** Delong, Lindholm, and Wüthrich (2021) used neural networks to estimate how the mixture weights, component shapes, and a common rate vary with policy characteristics. For 3,265 nonzero French motor claim amounts, they used an 80/20 training–validation split. They report mean validation log likelihoods of −8.5280 for their seven-component mixture and −8.7744 for a single-Gamma additive model. The mixture score is for a final network trained on all covariate rows to reproduce the fitted mixture parameters. The scoring rule rewards a well-fitted distribution. A dollar-scale error comparison is still needed to evaluate the predicted mean payment. The paper’s extreme-tail finding came from a separate simulation in which the fitted Gamma mixture underestimated the most extreme observations drawn from a lognormal mixture. [3, author manuscript, §3.2, Fig. 3.7 and §4, p. 30](https://lukaszdelong.pl/wp-content/uploads/2021/04/Gamma_MDN.pdf#page=30)

## 2.3 Which neural architectures appear most successful for tabular data?

**Residual networks and feature attention.** Gorishniy et al. (2021) compared architectures on 11 tabular datasets. A tuned residual network was a competitive baseline. Their Feature Tokenizer Transformer (FT-Transformer), which lets features within a single record attend to one another, led the neural comparisons on most tasks. In the tuned ensemble comparison, boosted trees performed better on California Housing, Adult, and Yahoo. Table 1 also shows a limit on transferring these findings to flood insurance. All four tasks scored by RMSE used exclusively numerical inputs. Seven of the nine predictors retained for this Florida cohort are categorical. [4, Tables 1, 2 and 4](https://proceedings.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf#page=6)

**Efficient ensembles of dense networks.** Gorishniy, Kotelnikov, and Babenko (2025) introduced TabM, which shares weights among several multilayer perceptrons (MLPs) and averages their predictions for each observation. Their benchmark covered 28 regression and 18 classification datasets. Nine used domain-aware splits, including eight with time-based splits. The TabM-mini variant with piecewise-linear embeddings of numerical features had the best mean rank in the main comparison. The authors assessed computational cost through training time and inference throughput. That combination of rank and efficiency makes a shared-weight ensemble a candidate for comparison with the compact MLP on Florida validation claims. [5, Table 1 and Figs. 3–4](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf#page=7)

The choice of comparator and score determines which findings transfer to the Florida study.

| Study | Most relevant comparison | Implication for this project |
|---|---|---|
| Salas et al. [1] | Boosted trees led the county-level comparison of regressors on individual NFIP records. | A boosted-tree benchmark would test whether a gain over linear regression also holds against a strong nonlinear method. |
| Holvoet et al. [2] | Adding a neural correction to a conventional severity model gave mixed results across portfolios and folds. | Score the baseline and the network on the same future claims. |
| Delong et al. [3] | A Gamma mixture improved the validation log likelihood of motor claim amounts. | Use a density score if estimating a distribution becomes an objective. Use dollar RMSE for the present mean-payment comparison. |
| Gorishniy et al. [4] | Feature attention was competitive, with tree ensembles leading on several tasks. | Residual and attention-based networks are plausible extensions if the compact MLP leaves meaningful validation error. |
| Gorishniy et al. [5] | A shared-weight MLP ensemble with numerical embeddings had the strongest average rank in the main comparison. | Evaluate any ensemble gain on the chronological split and weigh it against training and inference cost. |

The most directly relevant evidence favors retaining a strong conventional comparator. The broader benchmarks identify two viable neural extensions, feature attention and shared-weight dense ensembles. Their relative value for NFIP depends on how accurately each predicts future claim payments.

## 2.4 Implications for the benchmark, neural model, and evaluation

The initial comparison will use a **conventional linear regression benchmark and a compact multilayer perceptron (MLP)**. Comparing their future-period errors tests whether the fitted MLP improves on linear regression using the same underlying predictors. Any difference reflects the combined effects of model form, regularization, and optimization. A Gamma GLM with a log link is a motivated actuarial extension. A boosted-tree comparator would test whether the MLP improves on a competitive nonlinear alternative.

The MLP will use the verified **115-column neural representation**. The classical model will use the corresponding **108-column representation**, with its intercept handled during fitting. Both use the same nine retained predictors. The classical matrix omits one reference indicator for each of seven categorical predictors. Layer widths, regularization, optimization settings, and stopping criteria remain choices for the model-development section, using training and validation data only.

The current supervised unit is an individual published claim record with tabular predictors. It therefore does not supply the spatial image structure that motivates a CNN or the ordered within-example sequence that motivates an LSTM or GRU. The monthly plots in Section 1 provide temporal context; they do not change the supervised task into aggregate forecasting. An MLP is consequently an appropriate initial architecture, even though more elaborate models are available.

The primary estimand remains

$$
\mu(x)=E\!\left[Y_{2025}\mid X=x,\ \text{observed positive building payment},\ \text{defined Florida cohort}\right].
$$

Dollar-scale squared-error training targets this conditional mean. RMSE should therefore be central to the comparison, supplemented by mean absolute error (MAE) and observed-versus-predicted payment totals. MAE describes absolute error but, if used as the training objective, targets a conditional median instead. Tail and subgroup diagnostics should be specified before final test evaluation; any development-time thresholds should come from training data. These are project evaluation choices motivated by the completed EDA, not results already obtained.

A log-link mean model also differs from training on a logged response: $\mu(x)=\exp\{f_\theta(x)\}$ parameterizes a positive mean, whereas simply exponentiating a prediction of $E[\log Y\mid X]$ does not generally recover $E[Y\mid X]$. If a positive-output/Gamma-deviance variant is implemented, it should be identified as an actuarial extension and assessed on the same dollar-scale outcomes. The skewed marginal histogram alone is insufficient justification for a Gamma likelihood.

## 2.5 How this project extends the reviewed work

The contribution is a **reproducible application and temporal comparison**, rather than a new neural architecture or a claim that NFIP machine learning is novel. It differs from the reviewed studies in four concrete respects:

1. **A precisely restricted response.** It predicts observed positive building payments in constant dollars. Missing, zero, and negative payments are separately audited; contents and compliance payments are excluded from the target. The resulting interpretation is narrower than a full frequency–severity tariff or total flood-loss model.
2. **A fixed future-period assessment.** The 2000–2018 / 2019–2020 / 2021–2023 split evaluates performance across changing event and administrative conditions. It provides a different test from repeated random partitions, without claiming that temporal evaluation is new to the literature.
3. **Explicit compatibility across coding eras.** The documented occupancy correction gives newer codes a residential/nonresidential meaning supported in training. Training-only support rules prevent unseen categories from activating never-trained input columns. This addresses a concrete representation problem affecting 31,742 test records; it is not itself evidence of improved prediction.
4. **Conservative predictor timing and interpretation.** Payment-administration variables and post-loss damage assessments are excluded. Public claim IDs cannot establish independence across properties, and the retrospective extract cannot establish when each predictor value became available. These limitations remain relevant even after the release passes its consistency checks.

Model evaluation will determine whether any gain from the neural network justifies its complexity. A small, unstable, or absent improvement would still be a meaningful result for this dataset and design.

## 2.6 Connection to the supplied course materials

The course’s *Training a Deep Neural Network with Time Series Data* notebook supplies a transparent starting pattern: two ReLU dense layers followed by a scalar linear output (one-based cells 19–22). Here, that dense regression pattern is adapted to claim-level vectors; the notebook’s time windows are not transferred. *Week 2 part 2 regularization* supports the split/mismatch discussion (slides 2–5), dropout (slides 10–13), and early stopping (slide 15). *Week 3 optimization algorithms* motivates training-based normalization (slides 2–3). IDC 6200 Slides 1 provides the distinction between response types and the GLM’s conditional distribution, predictor, and link. Gamma mixtures, CANNs, FT-Transformer, and TabM are literature extensions rather than methods claimed to have been taught in those lessons.

### Project evidence and status

Project-specific counts and EDA findings above come from the completed Section 1 report. The supplied verification results for `FEMA_NFIP_Section_1_verified_modeling_artifacts.zip` report bit-for-bit preprocessor replay of all six feature matrices, unchanged IDs/splits/targets, and **161 passing checks with two documented limitations**. The accompanying `.verification.json` receipt records release checksums. These are reproducibility results, not predictive-performance results. No NFIP benchmark or neural-model scores are claimed in this literature review.

## References

**[1]** Salas, J., Saha, A., & Ravela, S. (2023). Learning inter-annual flood loss risk models from historical flood insurance claims. *Journal of Environmental Management, 347*, 118862. [https://doi.org/10.1016/j.jenvman.2023.118862](https://doi.org/10.1016/j.jenvman.2023.118862). [Published abstract](https://pubmed.ncbi.nlm.nih.gov/37806269/). [Open author preprint](https://arxiv.org/html/2212.08660v1), titled *Learning Inter-Annual Flood Loss Risk Models From Historical Flood Insurance Claims and Extreme Rainfall Data* (2022). Detailed method descriptions in this review refer to that accessible preprint; it is not counted as a separate study.

**[2]** Holvoet, F., Antonio, K., & Henckaerts, R. (2025). Neural networks for insurance pricing with frequency and severity data: A benchmark study from data preprocessing to technical tariff. *North American Actuarial Journal, 29*(3), 519–562. [https://doi.org/10.1080/10920277.2025.2451860](https://doi.org/10.1080/10920277.2025.2451860). [Open author manuscript](https://arxiv.org/pdf/2310.12671v4). For severity, see §2 for the response and weights, §3.1 for the CANN, Appendix B, Table 12 for all six folds, and Appendix C, Table 13 for the first-fold tests.

**[3]** Delong, Ł., Lindholm, M., & Wüthrich, M. V. (2021). Gamma Mixture Density Networks and their application to modelling insurance claim amounts. *Insurance: Mathematics and Economics, 101*, Part B, 240–261. [https://doi.org/10.1016/j.insmatheco.2021.08.003](https://doi.org/10.1016/j.insmatheco.2021.08.003). [Open author manuscript](https://lukaszdelong.pl/wp-content/uploads/2021/04/Gamma_MDN.pdf). See §3.2 and Fig. 3.7 for the simulated tail and §4, pp. 27–30 for the motor portfolio and validation scores.

**[4]** Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems, 34*, 18932–18943. [Conference paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/9d86d83f925f2149e9edb0ac3b49229c-Paper.pdf).

**[5]** Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). TabM: Advancing tabular deep learning with parameter-efficient ensembling. *International Conference on Learning Representations*. [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf). See Section 3.1 for the benchmark and split definitions and Section 4 for model comparisons.

**Course sources:** *Deep Learning Final Project Guidelines*, Section 2; the supplied `course_files_export.zip` teaching files identified above; and `IDC_6200_Slides_1 (1).pdf`. These course references support alignment with the assignment and are separate from the five research studies.
