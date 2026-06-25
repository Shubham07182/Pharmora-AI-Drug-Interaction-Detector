import re


_DOSAGE_PATTERN = re.compile(r'\b\d+(\.\d+)?\s*(mg|mcg|ml|iu|g)\b')

_NON_ALPHA_PATTERN = re.compile(r'[^a-zA-Z\s]')
_EXTRA_SPACE_PATTERN = re.compile(r'\s+')

STOPWORDS = {
    "tablet", "tablets", "capsule", "capsules", "syrup", "injection",
    "drops", "ointment", "cream",
    "take", "daily", "morning", "night", "evening", "afternoon",
    "once", "twice", "thrice", "times", "day", "days", "week", "weeks",
    "before", "after", "meal", "meals", "food", "empty", "stomach",
    "dose", "dosage", "mg", "mcg", "ml", "iu",
    "dr", "rx", "sig", "refill", "patient", "name", "date", "mr", "mrs",
}


def clean_text(text):
    text = text.lower()
    text = _DOSAGE_PATTERN.sub('', text)
    text = _NON_ALPHA_PATTERN.sub(' ', text)
    text = _EXTRA_SPACE_PATTERN.sub(' ', text).strip()
    return text


def extract_medicine_names(text):
    cleaned_text = clean_text(text)
    words = cleaned_text.split()

    medicines = [
        word for word in words
        if word not in STOPWORDS and len(word) > 2
    ]

   
    seen = set()
    deduped = []
    for word in medicines:
        if word not in seen:
            seen.add(word)
            deduped.append(word)

    return deduped
