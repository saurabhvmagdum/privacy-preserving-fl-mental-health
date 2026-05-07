"""
Tabular-to-Text Serialization Module
=====================================
Converts tabular survey/clinical data rows into natural language text
that DistilBERT can process (tokenize → classify).
"""

import logging
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class TabularSerializer:
    """Converts tabular mental health data to natural language text."""

    # ---- Reverse maps for human-readable text ----
    GENDER_MAP = {0: "male", 1: "female", 2: "non-binary", 3: "other gender"}
    DAYS_INDOOR_MAP = {
        0: "goes out every day",
        1: "stays indoors 1-14 days",
        2: "stays indoors 15-30 days",
        3: "stays indoors 31-60 days",
        4: "stays indoors more than 2 months"
    }
    MOOD_MAP = {0: "low", 1: "medium", 2: "high"}
    BOOL_MAP = {0: "no", 1: "yes"}
    TERNARY_MAP = {0: "no", 1: "maybe", 2: "yes"}
    EDU_MAP = {
        0: "high school", 1: "other", 2: "bachelor's degree",
        3: "master's degree", 4: "PhD"
    }
    EMP_MAP = {0: "unemployed", 1: "student", 2: "employed", 3: "retired"}
    MED_MAP = {0: "no medication", 1: "occasional medication",
               2: "regular medication", 3: "frequent medication"}
    SUB_MAP = {0: "no substance use", 1: "occasional substance use",
               2: "frequent substance use"}

    def __init__(self, config: dict):
        self.config = config
        self.max_seq_length = config.get("model", {}).get("max_seq_length", 256)

    def serialize_primary_row(self, row: Dict) -> str:
        """
        Convert a single primary dataset row to natural language.

        Example output:
            "A female from the United States working in corporate, not
             self-employed, with family history of mental health issues.
             Currently receiving treatment. Stays indoors 1-14 days.
             Reports growing stress with no changes in habits. Has
             mental health history. Mood swings: medium. No coping
             struggles. No work interest issues. Shows social weakness.
             Unlikely to seek mental health interview. Not sure about
             care options."
        """
        parts = []

        # Demographics
        gender = row.get("Gender", "")
        if isinstance(gender, str):
            gender_text = gender.lower()
        else:
            gender_text = self.GENDER_MAP.get(int(gender), "person")

        country = row.get("Country", "unknown location")
        occupation = row.get("Occupation", "unknown occupation")
        parts.append(
            f"A {gender_text} from {country} working in {occupation}"
        )

        # Self-employment
        self_emp = row.get("self_employed", 0)
        if isinstance(self_emp, str):
            self_emp_text = "self-employed" if self_emp.lower() == "yes" else "not self-employed"
        else:
            self_emp_text = "self-employed" if int(self_emp) == 1 else "not self-employed"
        parts.append(self_emp_text)

        # Family history
        fam = row.get("family_history", 0)
        if int(fam) == 1:
            parts.append("with family history of mental health issues")
        else:
            parts.append("with no family history of mental health issues")

        # Treatment
        treat = row.get("treatment", 0)
        if int(treat) == 1:
            parts.append("Currently receiving treatment.")
        else:
            parts.append("Currently not receiving treatment.")

        # Days indoors
        days = row.get("Days_Indoors", 1)
        if isinstance(days, str):
            parts.append(f"{days}.")
        else:
            parts.append(f"{self.DAYS_INDOOR_MAP.get(int(days), 'unknown indoor pattern')}.")

        # Stress & habits
        stress = row.get("Growing_Stress", 0)
        habits = row.get("Changes_Habits", 0)
        stress_text = "Reports growing stress" if int(stress) else "No growing stress"
        if isinstance(habits, str):
            habits_text = f"{habits.lower()} changes in habits"
        else:
            habits_text = f"{self.TERNARY_MAP.get(int(habits), 'unknown')} changes in habits"
        parts.append(f"{stress_text} with {habits_text}.")

        # Mental health history
        mhh = row.get("Mental_Health_History", 0)
        parts.append(
            "Has mental health history." if int(mhh) else "No mental health history."
        )

        # Mood swings
        mood = row.get("Mood_Swings", 1)
        if isinstance(mood, str):
            mood_text = mood.lower()
        else:
            mood_text = self.MOOD_MAP.get(int(mood), "unknown")
        parts.append(f"Mood swings: {mood_text}.")

        # Coping, work interest, social weakness
        coping = row.get("Coping_Struggles", 0)
        parts.append(
            "Struggles with coping." if int(coping) else "No coping struggles."
        )

        work = row.get("Work_Interest", 1)
        if isinstance(work, str):
            parts.append(f"Work interest: {work.lower()}.")
        else:
            parts.append(f"Work interest issues: {self.TERNARY_MAP.get(int(work), 'unknown')}.")

        social = row.get("Social_Weakness", 0)
        if isinstance(social, str):
            parts.append(f"Social weakness: {social.lower()}.")
        else:
            parts.append(
                f"Social weakness: {self.TERNARY_MAP.get(int(social), 'unknown')}."
            )

        return ", ".join(parts[:3]) + ". " + " ".join(parts[3:])

    def serialize_secondary_row(self, row: Dict) -> str:
        """
        Convert a single secondary dataset row to natural language.

        Example output:
            "A 56-year-old male with bachelor's degree, currently
             unemployed. Sleeps 6.0 hours. Physical activity: 0.4 hours.
             Social support: 3/10. Anxiety score: 4/20. Depression score:
             2/20. Stress level: 9/10. No family history of mental illness.
             No chronic illnesses. No medication. Not in therapy.
             Practices meditation. No substance use. Financial stress:
             4/10. Work stress: 3/10. Self-esteem: 7/10. Life
             satisfaction: 5/10. Loneliness: 1/10."
        """
        parts = []

        # Demographics
        age = row.get("Age", "unknown")
        gender = row.get("Gender", 0)
        if isinstance(gender, str):
            gender_text = gender.lower()
        else:
            gender_text = self.GENDER_MAP.get(int(gender), "person")

        edu = row.get("Education_Level", 0)
        if isinstance(edu, str):
            edu_text = edu.lower()
        else:
            edu_text = self.EDU_MAP.get(int(edu), "unknown education")

        emp = row.get("Employment_Status", 0)
        if isinstance(emp, str):
            emp_text = emp.lower()
        else:
            emp_text = self.EMP_MAP.get(int(emp), "unknown employment")

        parts.append(
            f"A {age}-year-old {gender_text} with {edu_text}, "
            f"currently {emp_text}"
        )

        # Health indicators
        sleep = row.get("Sleep_Hours", "unknown")
        activity = row.get("Physical_Activity_Hrs", "unknown")
        parts.append(f"Sleeps {sleep} hours. Physical activity: {activity} hours.")

        # Scores
        social = row.get("Social_Support_Score", "?")
        anxiety = row.get("Anxiety_Score", "?")
        depression = row.get("Depression_Score", "?")
        stress = row.get("Stress_Level", "?")
        parts.append(
            f"Social support: {social}/10. "
            f"Anxiety score: {anxiety}/20. "
            f"Depression score: {depression}/20. "
            f"Stress level: {stress}/10."
        )

        # Risk factors
        fam = row.get("Family_History_Mental_Illness", 0)
        chronic = row.get("Chronic_Illnesses", 0)
        parts.append(
            f"{'Has' if int(fam) else 'No'} family history of mental illness. "
            f"{'Has' if int(chronic) else 'No'} chronic illnesses."
        )

        # Treatment
        med = row.get("Medication_Use", 0)
        if isinstance(med, str):
            med_text = med.lower()
        else:
            med_text = self.MED_MAP.get(int(med), "unknown")
        therapy = row.get("Therapy", 0)
        meditation = row.get("Meditation", 0)
        sub = row.get("Substance_Use", 0)
        if isinstance(sub, str):
            sub_text = sub.lower()
        else:
            sub_text = self.SUB_MAP.get(int(sub), "unknown")

        parts.append(
            f"Uses {med_text}. "
            f"{'In' if int(therapy) else 'Not in'} therapy. "
            f"{'Practices' if int(meditation) else 'Does not practice'} meditation. "
            f"{sub_text.capitalize()}."
        )

        # Psychometric scores
        fin = row.get("Financial_Stress", "?")
        work_s = row.get("Work_Stress", "?")
        esteem = row.get("Self_Esteem_Score", "?")
        life = row.get("Life_Satisfaction_Score", "?")
        lonely = row.get("Loneliness_Score", "?")
        parts.append(
            f"Financial stress: {fin}/10. Work stress: {work_s}/10. "
            f"Self-esteem: {esteem}/10. Life satisfaction: {life}/10. "
            f"Loneliness: {lonely}/10."
        )

        return ". ".join(parts[:1]) + ". " + " ".join(parts[1:])

    def serialize_dataframe(
        self,
        df: pd.DataFrame,
        dataset_type: str = "primary"
    ) -> List[str]:
        """
        Serialize an entire DataFrame into a list of text strings.

        Args:
            df: Input DataFrame
            dataset_type: "primary" or "secondary"

        Returns:
            List of serialized text strings, one per row
        """
        serialize_fn = (
            self.serialize_primary_row if dataset_type == "primary"
            else self.serialize_secondary_row
        )

        texts = []
        for _, row in df.iterrows():
            text = serialize_fn(row.to_dict())
            texts.append(text)

        logger.info(
            f"Serialized {len(texts)} rows from {dataset_type} dataset. "
            f"Avg length: {sum(len(t) for t in texts) / max(len(texts), 1):.0f} chars"
        )
        return texts


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    from preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor(cfg)
    primary_df, secondary_df = preprocessor.run()

    serializer = TabularSerializer(cfg)

    # Show example serializations
    print("\n=== Primary Dataset Example ===")
    print(serializer.serialize_primary_row(primary_df.iloc[0].to_dict()))

    print("\n=== Secondary Dataset Example ===")
    print(serializer.serialize_secondary_row(secondary_df.iloc[0].to_dict()))
