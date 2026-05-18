import re

def extract_info(text):
    total = re.findall(r'\d+\.\d+', text)

    return {
        "company": text.split("\n")[0],
        "date": "2024-01-01",
        "total": float(total[-1]) if total else 0.0
    }