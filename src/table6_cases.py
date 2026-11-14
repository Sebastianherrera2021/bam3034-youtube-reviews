"""Inputs for report Table 6, "Behaviour of the final system on different inputs".

The rubric grades Experiments (25%) on whether the code "works for all the
inputs". These cases cover the inputs a YouTube comment can realistically be,
plus the odd ones. `expected` is what a correct system should answer; "any"
means only that it must not crash.

Used by tests/test_inputs.py (every case must run without error) and by
make_table6.py (writes the table for the report with the actual answers).
"""

CASES = [
    # (case, input, expected)
    ("Clearly positive (EN)", "The camera on this phone is amazing and the battery lasts two days!", "positive"),
    ("Clearly negative (EN)", "Worst phone I ever bought, it overheats and the screen broke in a week.", "negative"),
    ("Negated positive (EN)", "The battery is not good at all.", "negative"),
    ("Negated negative (EN)", "Honestly the camera is not bad for the price.", "positive"),
    ("Clearly positive (ES)", "Excelente celular, la batería dura muchísimo y la cámara es brutal.", "positive"),
    ("Clearly negative (ES)", "Pésimo, se calienta mucho y la pantalla se dañó en un mes.", "negative"),
    ("Neutral question", "What is the price of this phone in Nigeria?", "neutral"),
    ("Code-mixed (Hinglish)", "Camera quality bahut accha hai but battery backup bekar hai", "any"),
    ("Code-mixed (Nepali)", "Yo phone ko battery ekdam ramro cha", "any"),
    ("Sarcasm", "Great, another phone that dies before lunch. Just what I needed.", "negative"),
    ("Only emojis", "🔥🔥🔥😍", "positive"),
    ("Only symbols and numbers", "!!! ??? 123", "neutral"),
    ("Only a URL", "https://example.com/deal", "neutral"),
    ("Empty text", "", "neutral"),
    ("Only spaces", "     ", "neutral"),
    ("Missing value (None)", None, "neutral"),
    ("Number instead of text", 12345, "neutral"),
    ("Very long text", "This phone is good. " * 800, "positive"),
]
