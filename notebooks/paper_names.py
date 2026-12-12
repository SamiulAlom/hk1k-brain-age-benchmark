"""Reader-facing names, families and colours for the 20 evaluated models."""
NAMES = {
    "A0": "Median baseline", "A1": "Regional EEG GPR", "A1-G": "EEG GPR", "A1-L": "EEG LightGBM", "A6r": "Riemannian ridge",
    "A4b": "EEG ResNet", "A5": "EEG ResNet-LSTM", "A6": "EEG TCN",
    "A7-CBraMod-frozen": "CBraMod, frozen", "A7-CBraMod-ft": "CBraMod, fine-tuned",
    "A7-LaBraM-frozen": "LaBraM, frozen", "A7-LaBraM-ft": "LaBraM, fine-tuned",
    "A2": "ECG GPR", "A8": "ECG ResNet", "A8-Seq": "RR-LSTM",
    "A3-G": "EEG+ECG GPR", "A3-L": "EEG+ECG LightGBM", "A9": "EEG+ECG ResNet", "S_EEG": "EEG stack", "S_all": "EEG+ECG stack",
}
FAMILY = {
    "A0": "Baseline", "A1": "EEG features", "A1-G": "EEG features", "A1-L": "EEG features", "A6r": "EEG features",
    "A4b": "EEG networks", "A5": "EEG networks", "A6": "EEG networks",
    "A7-CBraMod-frozen": "Foundation", "A7-CBraMod-ft": "Foundation", "A7-LaBraM-frozen": "Foundation", "A7-LaBraM-ft": "Foundation",
    "A2": "ECG only", "A8": "ECG only", "A8-Seq": "ECG only",
    "A3-G": "EEG and ECG", "A3-L": "EEG and ECG", "A9": "EEG and ECG", "S_EEG": "Stacks", "S_all": "Stacks",
}
# Okabe-Ito hues; marker shape repeats the family so colour is never the only cue
STYLE = {"EEG networks": ("#0072B2", "o"), "Foundation": ("#E69F00", "D"), "EEG features": ("#009E73", "s"), "EEG and ECG": ("#CC79A7", "^"),
         "Stacks": ("#56B4E9", "P"), "ECG only": ("#D55E00", "v"), "Baseline": ("#777777", "X")}
GROUPS = ["0.2–0.6", "0.7–1.4", "1.5–2.6", "2.8–5.1", "5.3–8.9", "9.3–16.0"]  # released ages observed in each group (years)
