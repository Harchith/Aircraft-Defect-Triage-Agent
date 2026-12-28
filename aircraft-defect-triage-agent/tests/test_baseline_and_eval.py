from src.baseline import ATABaselineClassifier
from src.data_pipeline import generate_synthetic_sdr_dataset


def test_temporal_baseline_accuracy():
    df = generate_synthetic_sdr_dataset(num_records=300, seed=42)
    train_df = df[df["year"] <= 2022]
    test_df = df[df["year"] > 2022]

    clf = ATABaselineClassifier().fit(train_df)
    preds = clf.predict(test_df["clean_description"].tolist())
    acc = sum(p == t for p, t in zip(preds, test_df["ata_chapter"].tolist())) / len(test_df)
    assert acc >= 0.70
