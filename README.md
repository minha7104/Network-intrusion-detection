# Network Intrusion Detection on NSL-KDD

**Machine learning models that classify network connections as normal or attack, evaluated the way a real
deployment would meet them: on attack types they have never seen.**

**Live demo:** https://minha7104.github.io/network-intrusion-detection/

![Random split vs official test](results/figures/fig1_random_split_vs_test.png)

## Key findings

All four models score **98–99.9% accuracy on a random split** of the training file. On the official test
set (KDDTest+), which contains 17 attack types never seen in training, accuracy falls to **74–81%**.

| Model | Random split | KDDTest+ accuracy | Attacks detected | False alarms | New attack types detected | KDDTest-21 accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 98.4% | 74.5% | 60.9% | 7.6% | 25.7% | 51.5% |
| Random Forest | 99.9% | 77.5% ± 0.6 | 62.4% | 2.7% | 27.8% | 57.1% |
| Gradient Boosting | 99.9% | 79.7% ± 0.8 | 66.4% | 2.8% | 39.2% | 61.3% |
| Neural Network (MLP) | 99.8% | **81.2% ± 1.6** | **71.1%** | 5.5% | **45.8%** | **64.2%** |

*Mean ± standard deviation over 3 training runs (seeds 0–2), alert threshold 0.5. Bootstrap 95% confidence
intervals are in `results/ci_kddtest_plus.csv`.*

1. **A random train/test split gives a misleading result.** It puts the same attack types on both sides, so every model
   looks near-perfect. The official test set is the honest measure.
2. **New attack types are the main weakness.** Gradient Boosting detects 77.6% of attacks of types it was trained on,
   but only 39.2% of new types. The neural network generalises best (45.8%).
3. **Floods and scans are easy to catch; break-ins are not.** DoS and Probe attacks are detected about 75–89% of the time.
   Remote-to-local break-ins (R2L) are detected only 2.5–19.8% of the time. For example, `guess_passwd` has
   53 training records and 1,231 test records, and Gradient Boosting detects none of the test records.
4. **The alert threshold matters as much as the model choice.** At threshold 0.5, the Gradient Boosting model used in the demo detects
   65% of attacks with 2.8% false alarms. On the ROC curve, allowing 5% false alarms would raise detection to 86%.
   Choosing that threshold properly needs traffic from the network it will protect.
5. **Weighting rare classes helps the five-class model.** When the model has to name the attack family
   (Normal / DoS / Probe / R2L / U2R), class-balanced training raises macro F1 from 0.53 to 0.63.
   It also lifts R2L recall from 9% to 20% and U2R recall from 10% to 28%. Most missed break-ins are still labelled "Normal".
6. **The model relies most on bytes sent by the source (`src_bytes`).** Shuffling it drops F1 by 0.10. Next come
   `dst_bytes` and the host-level error rates.

| | |
|---|---|
| ![By family](results/figures/fig2_detection_by_family.png) | ![Seen vs unseen](results/figures/fig3_seen_vs_unseen.png) |
| ![ROC](results/figures/fig5_roc.png) | ![Five-class](results/figures/fig4_confusion_5class.png) |

## Data

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) (Tavallaee et al., 2009) is the cleaned version of the
KDD Cup 1999 intrusion detection data. Each record is one network connection with 41 features (protocol,
service, bytes sent, error rates, connection counts and so on) and a label.

| File | Connections | Attack share | Attack types |
|---|---|---|---|
| KDDTrain+ (training) | 125,973 | 46.5% | 22 |
| KDDTest+ (official test) | 22,544 | 56.9% | 37 (17 not in training) |
| KDDTest-21 (hardest test records) | 11,850 | 81.8% | 37 |

Attack types are grouped into four families: **DoS** (denial of service), **Probe** (scanning), **R2L**
(remote-to-local, unauthorised access from outside) and **U2R** (user-to-root, privilege escalation).

## Method

- **Preprocessing:** one-hot encoding for `protocol_type`, `service` and `flag` (unknown values ignored),
  a log(1 + x) transform for skewed counts and byte totals, and standard scaling. Preprocessing and model are
  saved as a single scikit-learn pipeline, so the web app prepares data exactly as in training.
- **Models:** Logistic Regression, Random Forest (200 trees), Gradient Boosting (HistGradientBoosting,
  300 iterations), and a neural network (MLP with 128 and 64 hidden units and early stopping).
- **Evaluation:** a random 80/20 split of KDDTrain+ for comparison, then training on all of KDDTrain+ and
  testing on KDDTest+ and KDDTest-21. Results are reported for 3 seeds, with bootstrap confidence intervals,
  detection by attack family, detection of seen vs unseen attack types, detection at fixed false alarm rates,
  a five-class model, and permutation feature importance.
- **Deployed model:** Gradient Boosting. It was chosen for the web app because its file is small (0.2 MB)
  and its predictions are fast. The neural network is somewhat more accurate.

## Repository

```
index.html                  project website (GitHub Pages)
app.py                      web app (Gradio): findings, analyse your own traffic file, figures
src/
  nids.py                   column names, attack families, data loading, preprocessing pipeline
  get_data.py               downloads NSL-KDD and checks the files are genuine (SHA-256)
  train.py                  the full study: trains models, writes results, figures and the model
notebooks/
  nids_study.ipynb          runs the whole study in Google Colab and shows the results
models/
  nids_model.joblib         trained pipeline used by the app
  model_info.json           model details and test scores
data/
  sample_traffic.csv        300 labelled records from KDDTest+ for the demo
results/                    all result tables (CSV) and figures
```

## How to run

```bash
pip install -r requirements.txt
python src/get_data.py      # downloads the NSL-KDD files into data/
python src/train.py         # about 3 minutes on a laptop CPU
python app.py               # opens the web app at http://127.0.0.1:7860
```

Or open `notebooks/nids_study.ipynb` in Google Colab and run all cells.

## Limitations

- NSL-KDD was built from simulated 1998 network traffic. It is a standard benchmark for comparing methods,
  but modern traffic and attacks look different. These results do not show performance on a live network today.
- The 0.5 threshold is a default. A real deployment would set it using traffic from the network being protected.
- U2R has only 52 training and 67 test records, so its numbers are uncertain.

## Reference

Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99 data set.
*IEEE Symposium on Computational Intelligence for Security and Defense Applications.*

## Author

Minha Idris · Master of Applied Artificial Intelligence, University of Wollongong in Dubai
