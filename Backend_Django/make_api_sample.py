
from pathlib import Path
import pandas as pd

# عدّلي المسار إذا كان اسم مجلد البيانات مختلفاً
project_root = Path(__file__).resolve().parent.parent

source = (
    project_root
    / "Data_and_AI"
    / "data"
    / "raw_data"
    / "CICIOT23"
    / "test"
    / "test.csv"
)

output = Path(__file__).resolve().parent / "api_test_sample.csv"

if not source.exists():
    raise FileNotFoundError(f"Dataset not found: {source}")

df = pd.read_csv(source, nrows=100)
df.to_csv(output, index=False)

print("Sample created successfully!")
print("Shape:", df.shape)
print("File:", output)
print("Columns:", list(df.columns))

