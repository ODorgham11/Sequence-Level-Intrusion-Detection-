# Sequence-Level Intrusion Detection

An unsupervised intrusion detector: a 1D-CNN + bidirectional LSTM autoencoder learns what **normal** network traffic looks like, then flags sequences it reconstructs badly as attacks.

Built with Python, Keras/TensorFlow and scikit-learn on the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset.

## How it works

1. **Prepare:** one-hot encode the categorical fields, scale everything to 0–1 (196 features).
2. **Window:** group records into sequences of 10.
3. **Train on normal traffic only:** 36,990 sequences labelled normal.
4. **Detect:** a reconstruction error above a threshold means "attack".

```text
10 records x 196 features
  -> Conv1D (128) -> BiLSTM (64) -> bottleneck -> BiLSTM (64) -> reconstruction
  -> mean absolute error > threshold ? attack : normal
```

## Results

175,331 test sequences, threshold 0.01197:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 0.80 | 0.77 | 0.78 |
| Attack | 0.89 | 0.91 | 0.90 |

Overall accuracy is 0.86. The model raised 13,156 false alarms and missed 10,547 attacks.

## Known limits

- **The threshold was chosen on the test set** (best F1 of 100 values), so these scores are optimistic. A fair number needs a separate validation set.
- **Each window is labelled by the record that follows it**, not by a record inside it. The score therefore depends on neighbouring rows sharing a label.
- The data is flow records from the UNSW-NB15 CSV files, not raw packets, and sequences follow the row order of the files.
- A false alarm rate of about 23% on normal traffic is too high for a real SOC.

## Run it

1. Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` and put them next to the notebook.
2. `pip install pandas numpy matplotlib seaborn scikit-learn tensorflow notebook`
3. Open `intrusion_detection.ipynb` and run all cells. A GPU helps: training runs for up to 60 epochs.

## Next steps

- Choose the threshold on a validation split and report the test score once.
- Fix the window labels, then compare with a simple baseline such as Isolation Forest.
