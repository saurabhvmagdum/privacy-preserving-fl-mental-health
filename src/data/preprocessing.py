"""
Data Preprocessing Module
=========================
Loads and cleans the two mental health datasets:
  1. Mental Health Dataset (292K rows, tabular survey)
  2. Anxiety & Depression Dataset (1,200 rows, clinical scores)
"""

import os
import logging
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Loads, cleans, and prepares both mental health datasets."""

    # ---- Primary dataset column definitions ----
    PRIMARY_BINARY_COLS = [
        "self_employed", "family_history", "treatment",
        "Growing_Stress", "Mental_Health_History", "Coping_Struggles"
    ]
    PRIMARY_TERNARY_COLS = [
        "Changes_Habits", "Work_Interest", "Social_Weakness",
        "mental_health_interview", "care_options"
    ]
    PRIMARY_CATEGORICAL_COLS = [
        "Gender", "Country", "Occupation", "Days_Indoors", "Mood_Swings"
    ]

    # ---- Secondary dataset definitions ----
    SECONDARY_NUMERIC_COLS = [
        "Age", "Sleep_Hours", "Physical_Activity_Hrs", "Social_Support_Score",
        "Anxiety_Score", "Depression_Score", "Stress_Level",
        "Financial_Stress", "Work_Stress", "Self_Esteem_Score",
        "Life_Satisfaction_Score", "Loneliness_Score"
    ]
    SECONDARY_CATEGORICAL_COLS = [
        "Gender", "Education_Level", "Employment_Status",
        "Medication_Use", "Substance_Use"
    ]
    SECONDARY_BINARY_COLS = [
        "Family_History_Mental_Illness", "Chronic_Illnesses",
        "Therapy", "Meditation"
    ]

    def __init__(self, config: dict):
        """
        Args:
            config: Dictionary from config.yaml
        """
        self.config = config
        self.primary_path = config["paths"]["primary_dataset"]
        self.secondary_path = config["paths"]["secondary_dataset"]
        self.processed_dir = config["paths"]["processed_data"]
        self.random_seed = config["data"]["random_seed"]
        os.makedirs(self.processed_dir, exist_ok=True)

    # ==================================================================
    # Public API
    # ==================================================================

    def load_and_clean_primary(self) -> pd.DataFrame:
        """Load and clean the primary mental health survey dataset."""
        logger.info(f"Loading primary dataset from {self.primary_path}")
        df = pd.read_csv(self.primary_path)
        logger.info(f"  Raw shape: {df.shape}")

        # Drop timestamp (not useful for classification)
        if "Timestamp" in df.columns:
            df = df.drop(columns=["Timestamp"])

        # Handle missing values
        missing_pct = df.isnull().sum() / len(df) * 100
        cols_with_missing = missing_pct[missing_pct > 0]
        if len(cols_with_missing) > 0:
            logger.info(f"  Missing values:\n{cols_with_missing}")

        # Fill missing self_employed (most common missing field)
        if "self_employed" in df.columns:
            df["self_employed"] = df["self_employed"].fillna("No")

        # Standardize binary columns
        for col in self.PRIMARY_BINARY_COLS:
            if col in df.columns:
                df[col] = df[col].map({"Yes": 1, "No": 0, "yes": 1, "no": 0})
                df[col] = df[col].fillna(0).astype(int)

        # Standardize ternary columns
        ternary_map = {"Yes": 2, "Maybe": 1, "Not sure": 1, "No": 0}
        for col in self.PRIMARY_TERNARY_COLS:
            if col in df.columns:
                df[col] = df[col].map(ternary_map).fillna(0).astype(int)

        # Encode ordinal: Mood_Swings
        if "Mood_Swings" in df.columns:
            mood_map = {"Low": 0, "Medium": 1, "High": 2}
            df["Mood_Swings"] = df["Mood_Swings"].map(mood_map).fillna(1).astype(int)

        # Encode ordinal: Days_Indoors
        if "Days_Indoors" in df.columns:
            days_map = {
                "Go out Every day": 0,
                "1-14 days": 1,
                "15-30 days": 2,
                "31-60 days": 3,
                "More than 2 months": 4
            }
            df["Days_Indoors"] = df["Days_Indoors"].map(days_map).fillna(1).astype(int)

        # Drop any remaining NaN rows
        before = len(df)
        df = df.dropna()
        logger.info(f"  Dropped {before - len(df)} rows with remaining NaN")
        logger.info(f"  Clean shape: {df.shape}")

        return df

    def load_and_clean_secondary(self) -> pd.DataFrame:
        """Load and clean the anxiety/depression clinical dataset."""
        logger.info(f"Loading secondary dataset from {self.secondary_path}")
        df = pd.read_csv(self.secondary_path)
        logger.info(f"  Raw shape: {df.shape}")

        # Encode categorical columns
        if "Gender" in df.columns:
            gender_map = {"Male": 0, "Female": 1, "Non-Binary": 2, "Other": 3}
            df["Gender"] = df["Gender"].map(gender_map).fillna(0).astype(int)

        if "Education_Level" in df.columns:
            edu_map = {
                "High School": 0, "Other": 1, "Bachelor's": 2,
                "Master's": 3, "PhD": 4
            }
            df["Education_Level"] = df["Education_Level"].map(edu_map).fillna(0).astype(int)

        if "Employment_Status" in df.columns:
            emp_map = {"Unemployed": 0, "Student": 1, "Employed": 2, "Retired": 3}
            df["Employment_Status"] = df["Employment_Status"].map(emp_map).fillna(0).astype(int)

        if "Medication_Use" in df.columns:
            med_map = {"None": 0, "Occasional": 1, "Regular": 2, "Frequent": 3}
            df["Medication_Use"] = df["Medication_Use"].map(med_map).fillna(0).astype(int)

        if "Substance_Use" in df.columns:
            sub_map = {"None": 0, "Occasional": 1, "Frequent": 2}
            df["Substance_Use"] = df["Substance_Use"].map(sub_map).fillna(0).astype(int)

        # Drop NaN
        before = len(df)
        df = df.dropna()
        logger.info(f"  Dropped {before - len(df)} rows with remaining NaN")
        logger.info(f"  Clean shape: {df.shape}")

        return df

    def compute_class_weights(self, labels: pd.Series) -> Dict[int, float]:
        """Compute inverse-frequency class weights for balanced training."""
        counts = labels.value_counts()
        total = len(labels)
        n_classes = len(counts)
        weights = {}
        for cls_idx, count in counts.items():
            weights[cls_idx] = total / (n_classes * count)
        logger.info(f"  Class weights: {weights}")
        return weights

    def generate_classification_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Generate 7-class classification labels from the primary dataset.
        
        Uses a rule-based approach based on survey feature combinations
        to assign mental health condition labels matching the model's
        7-class output.
        
        Labels: 0=Anxiety, 1=Bipolar, 2=Depression, 3=Normal,
                4=Personality Disorder, 5=Stress, 6=Suicidal
        """
        labels = []
        for _, row in df.iterrows():
            stress = row.get("Growing_Stress", 0)
            mood = row.get("Mood_Swings", 1)
            coping = row.get("Coping_Struggles", 0)
            work = row.get("Work_Interest", 1)
            social = row.get("Social_Weakness", 0)
            history = row.get("Mental_Health_History", 0)
            treatment = row.get("treatment", 0)
            days_in = row.get("Days_Indoors", 1)
            changes = row.get("Changes_Habits", 0)
            family = row.get("family_history", 0)

            # Scoring heuristic
            risk_score = (
                int(stress) * 2 + int(mood) + int(coping) * 2 +
                (2 - int(work)) + int(social) + int(history) * 2 +
                int(days_in) + int(changes) + int(family)
            )

            if risk_score <= 3:
                labels.append(3)  # Normal
            elif risk_score <= 6:
                if int(stress) and int(days_in) >= 2:
                    labels.append(5)  # Stress
                else:
                    labels.append(3)  # Normal
            elif risk_score <= 9:
                if int(mood) == 2:  # High mood swings
                    labels.append(1)  # Bipolar
                elif int(social) >= 1 and int(coping):
                    labels.append(0)  # Anxiety
                else:
                    labels.append(5)  # Stress
            elif risk_score <= 12:
                if int(coping) and int(days_in) >= 3:
                    labels.append(2)  # Depression
                elif int(mood) == 2 and int(changes) >= 1:
                    labels.append(1)  # Bipolar
                else:
                    labels.append(0)  # Anxiety
            else:
                if int(coping) and int(days_in) >= 4 and risk_score >= 15:
                    labels.append(6)  # Suicidal
                elif int(social) >= 2 and int(mood) >= 1:
                    labels.append(4)  # Personality Disorder
                elif int(days_in) >= 3 and int(changes) >= 1:
                    labels.append(2)  # Depression
                else:
                    labels.append(0)  # Anxiety

        return pd.Series(labels, name="label")

    def save_processed(self, df: pd.DataFrame, name: str) -> str:
        """Save processed DataFrame to CSV."""
        path = os.path.join(self.processed_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        logger.info(f"  Saved processed data to {path}")
        return path

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Full preprocessing pipeline. Returns (primary_df, secondary_df)."""
        primary = self.load_and_clean_primary()
        labels = self.generate_classification_labels(primary)
        primary["label"] = labels
        self.save_processed(primary, "primary_clean")

        secondary = self.load_and_clean_secondary()
        self.save_processed(secondary, "secondary_clean")

        logger.info("Preprocessing complete.")
        return primary, secondary


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    preprocessor = DataPreprocessor(cfg)
    primary_df, secondary_df = preprocessor.run()
    
    print(f"\nPrimary dataset: {primary_df.shape}")
    print(f"Label distribution:\n{primary_df['label'].value_counts().sort_index()}")
    print(f"\nSecondary dataset: {secondary_df.shape}")
