
import os
import json
import re
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

# ==================================================
# STEP 1: CONFIGURATION
# ==================================================

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# Specify input CSV filename here
INPUT_FILE = "student_enrollment_raw.csv"

# Output folder and filenames
OUTPUT_FOLDER = "output"
OUTPUT_FILE = os.path.join(
    OUTPUT_FOLDER, "cleaned_students.csv"
)
REPORT_FILE = os.path.join(
    OUTPUT_FOLDER, "cleaning_report.csv"
)

BATCH_SIZE = 10
MODEL = "gpt-4o-mini"

# ==================================================
# STEP 2: EXTRACT - READ CSV FILE
# ==================================================

print("\n========== ETL PROCESS STARTED ==========")

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OpenAI API key is missing in .env file")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input CSV file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE, dtype=str).fillna("")

print("\nSTEP 1: DATA EXTRACTION")
print("------------------------------------------")
print("Input File:", INPUT_FILE)
print("Total Records:", len(df))
print("Columns:", list(df.columns))
print("\nOriginal Data:")
print(df.head())

if df.empty:
    raise ValueError("Input CSV contains no records.")

original_columns = list(df.columns)

# ==================================================
# STEP 3: TRANSFORM - AI DATA CLEANING
# ==================================================

def clean_data_with_openai(records, columns):

    prompt = f"""
You are an expert data cleaning assistant.

Clean the following student records.

CLEANING RULES:

1. Remove leading and trailing spaces.
2. Correct capitalization of student names.
3. Standardize city names.
4. Standardize course names.
5. Validate email addresses.
6. Preserve phone numbers as strings.
7. Do not invent missing information.
8. Do not invent or change student IDs.
9. Do not remove any student records.
10. Do not change valid information.
11. Preserve all original columns.
12. If a value is invalid or uncertain, preserve it
    and flag it for review rather than guessing.
13. Return exactly the same number of records.
14. Return fields using the original column names.

ORIGINAL COLUMNS:
{json.dumps(columns)}

INPUT RECORDS:
{json.dumps(records, ensure_ascii=False)}

Return JSON in this format:

{{
    "records": [
        {{
            "Student_ID": "STU1001",
            "Name": "Manoj K",
            "Email": "INVALID_EMAIL",
            "Phone": "9876543210",
            "Course": "Python",
            "City": "Chennai"
        }}
    ]
}}

Return only JSON.
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise data cleaning engine. "
                    "Never invent student information."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object"
        },
        temperature=0
    )

    result = json.loads(
        response.choices[0].message.content
    )

    cleaned_records = result.get("records")

    if not isinstance(cleaned_records, list):
        raise ValueError("Invalid AI response: records missing")

    if len(cleaned_records) != len(records):
        raise ValueError(
            "AI returned a different number of records."
        )

    cleaned_df = pd.DataFrame(cleaned_records)

    # Ensure original columns are preserved
    if set(cleaned_df.columns) != set(columns):
        raise ValueError(
            "AI changed the original CSV column structure."
        )

    return cleaned_df[columns]


# Process data in batches
print("\nSTEP 2: AI DATA TRANSFORMATION")
print("------------------------------------------")

cleaned_batches = []

for start in range(0, len(df), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(df))

    batch = df.iloc[start:end]

    print(
        f"Processing records {start + 1} to {end}..."
    )

    records = batch.to_dict(orient="records")

    cleaned_batch = clean_data_with_openai(
        records,
        original_columns
    )

    cleaned_batches.append(cleaned_batch)

cleaned_df = pd.concat(
    cleaned_batches,
    ignore_index=True
)

# ==================================================
# STEP 4: VALIDATION
# ==================================================

print("\nSTEP 3: DATA VALIDATION")
print("------------------------------------------")

# Strip unnecessary spaces
for column in cleaned_df.columns:

    cleaned_df[column] = (
        cleaned_df[column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

# Email validation
if "Email" in cleaned_df.columns:

    def validate_email(email):

        pattern = (
            r"^[A-Za-z0-9._%+-]+@"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
        )

        return (
            "Valid"
            if re.fullmatch(pattern, email)
            else "Invalid"
        )

    cleaned_df["Email_Status"] = (
        cleaned_df["Email"].apply(validate_email)
    )

# Indian mobile number validation
if "Phone" in cleaned_df.columns:

    def validate_phone(phone):

        digits = re.sub(r"\D", "", phone)

        if re.fullmatch(r"[6-9]\d{9}", digits):
            return "Valid"

        return "Invalid"

    cleaned_df["Phone_Status"] = (
        cleaned_df["Phone"].apply(validate_phone)
    )

# Duplicate student ID detection
if "Student_ID" in cleaned_df.columns:

    cleaned_df["Duplicate_ID_Status"] = (
        cleaned_df["Student_ID"]
        .duplicated(keep=False)
        .map({
            True: "Duplicate",
            False: "Unique"
        })
    )

# ==================================================
# STEP 5: LOAD - EXPORT CLEANED CSV
# ==================================================

print("\nSTEP 4: LOAD CLEANED DATA")
print("------------------------------------------")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

cleaned_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("Cleaned CSV saved:", OUTPUT_FILE)

# ==================================================
# STEP 6: GENERATE CLEANING REPORT
# ==================================================

report_data = {
    "Metric": [
        "Total Original Records",
        "Total Cleaned Records",
        "Invalid Emails",
        "Invalid Phone Numbers",
        "Duplicate Student IDs"
    ],
    "Count": [
        len(df),
        len(cleaned_df),
        (
            (cleaned_df["Email_Status"] == "Invalid").sum()
            if "Email_Status" in cleaned_df.columns else 0
        ),
        (
            (cleaned_df["Phone_Status"] == "Invalid").sum()
            if "Phone_Status" in cleaned_df.columns else 0
        ),
        (
            (cleaned_df["Duplicate_ID_Status"] == "Duplicate").sum()
            if "Duplicate_ID_Status" in cleaned_df.columns else 0
        )
    ]
}

report_df = pd.DataFrame(report_data)

report_df.to_csv(
    REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# STEP 7: FINAL SUMMARY
# ==================================================

print("\n========== ETL PROCESS COMPLETED ==========")

print("\nOriginal Records:", len(df))
print("Cleaned Records:", len(cleaned_df))

print("\nCleaning Report:")
print(report_df.to_string(index=False))

print("\nOutput Files:")
print("1.", OUTPUT_FILE)
print("2.", REPORT_FILE)

print("\n===========================================")
print("SUCCESS: AI ETL AUTOMATION COMPLETED")
print("===========================================")
