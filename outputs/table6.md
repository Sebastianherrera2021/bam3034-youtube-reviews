Table 6. Behaviour of the final system on different inputs

| Input type               | Input                                                           | Expected output   | Actual output   | Correct   |
|:-------------------------|:----------------------------------------------------------------|:------------------|:----------------|:----------|
| Clearly positive (EN)    | The camera on this phone is amazing and the b... (67 chars)     | positive          | positive        | Yes       |
| Clearly negative (EN)    | Worst phone I ever bought, it overheats and t... (71 chars)     | negative          | negative        | Yes       |
| Negated positive (EN)    | The battery is not good at all.                                 | negative          | negative        | Yes       |
| Negated negative (EN)    | Honestly the camera is not bad for the price.                   | positive          | positive        | Yes       |
| Clearly positive (ES)    | Excelente celular, la batería dura muchísimo ... (67 chars)     | positive          | positive        | Yes       |
| Clearly negative (ES)    | Pésimo, se calienta mucho y la pantalla se dañó en un mes.      | negative          | negative        | Yes       |
| Neutral question         | What is the price of this phone in Nigeria?                     | neutral           | neutral         | Yes       |
| Code-mixed (Hinglish)    | Camera quality bahut accha hai but battery backup bekar hai     | No error          | negative        | Yes       |
| Code-mixed (Nepali)      | Yo phone ko battery ekdam ramro cha                             | No error          | neutral         | Yes       |
| Sarcasm                  | Great, another phone that dies before lunch. ... (64 chars)     | negative          | positive        | No        |
| Only emojis              | 🔥🔥🔥😍                                                            | positive          | positive        | Yes       |
| Only symbols and numbers | !!! ??? 123                                                     | neutral           | neutral         | Yes       |
| Only a URL               | https://example.com/deal                                        | neutral           | neutral         | Yes       |
| Empty text               | "" (empty)                                                      | neutral           | neutral         | Yes       |
| Only spaces              | "     " (spaces)                                                | neutral           | neutral         | Yes       |
| Missing value (None)     | None                                                            | neutral           | neutral         | Yes       |
| Number instead of text   | 12345                                                           | neutral           | neutral         | Yes       |
| Very long text           | This phone is good. This phone is good. This ... (16,000 chars) | positive          | positive        | Yes       |

Errors: 0 of 18 inputs. Correct: 17 of 18. Classifier: XLM-T (cardiffnlp/twitter-xlm-roberta-base-sentiment), rule: empty input, rule: no words to judge.