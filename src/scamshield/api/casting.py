"""Does a synthetic voice suit the script it reads? (Owner C; used only to choose demo audio.)

The dataset gave voices to scripts in rotation, so a female voice can introduce herself as "Inspector Rakesh". The
detector does not care, but a listener does. The recordings and the evaluation stay as they are; the demo simply
prefers clips where the voice and the speaker named in the opening agree."""
from __future__ import annotations

import re

MALE_VOICES = ("Guy", "Ryan", "Prabhat", "William")
# first names and Hindi verb forms that appear in the openings of the project's (fictional) scripts
MALE_CUES = ("Rakesh", "Anil", "Kevin", "Amit", "Rahul", "Vikram", "Deepak", "Sanjay", "Ramesh", "Rajesh", "Suresh",
             "Kunal", "Priyansh", "bol raha", "raha hoon", "raha hu")
FEMALE_CUES = ("Priya", "Sunita", "Neha", "Deepa", "Ananya", "Anjali", "Rekha", "bol rahi", "rahi hoon", "rahi hu")
OPENING_CHARS = 200


def voice_fits(text: str, voice: str) -> bool:
    """False when the opening of the script names, or speaks as, someone of the other gender than the voice."""
    wrong = FEMALE_CUES if any(v in voice for v in MALE_VOICES) else MALE_CUES
    return re.search(r"\b(" + "|".join(wrong) + r")\b", text[:OPENING_CHARS], re.IGNORECASE) is None
