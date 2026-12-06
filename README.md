# Mining Competitive Insights from YouTube Reviews

BAM-3034 Sentiment Analysis & Text Mining - Sebastian Herrera, Aakash, Bibidh and Moses.
Instructor: Hitham Jleed. Final report: `docs/BAM3034_Project_Report.pdf` (and .docx); slides: `docs/BAM3034_Presentation.pdf`.

The pipeline turns YouTube comments on smartphone reviews from India, Nepal,
Latin America (Colombia and Mexico) and Nigeria into reputation scores by brand,
aspect and market. Data: 7,952 customer comments from 52 videos and 23 channels.
Final model: XLM-T zero-shot (accuracy .79, macro F1 .78 on 800 human-reviewed
comments), ahead of the best classical model (linear SVM + TF-IDF, .65) and VADER (.50).

```
collect (Sebastian) -> clean + aspects (Aakash) -> sentiment (Bibidh) -> scores + charts (Moses)
find_videos.py         src/preprocess.py           train_models.py       src/scores.py
collect.py                                         src/model.py
                         pipeline.py ties them together (the application)
```

## 1. Setup (Windows)

```bat
cd bam3034-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q          :: offline tests, should all pass
```

## 2. Get a YouTube Data API key (one per person is fine)

1. Go to <https://console.cloud.google.com/> and create a project (e.g. `bam3034-youtube`).
2. *APIs & Services -> Library*, search **YouTube Data API v3**, click **Enable**.
3. *APIs & Services -> Credentials -> Create credentials -> API key*.
4. *Edit API key -> API restrictions -> Restrict key -> YouTube Data API v3*, save.
5. Copy `.env.example` to `.env` and paste the key after `YOUTUBE_API_KEY=`.

`.env` is in `.gitignore`: never commit it or paste the key in the group chat.

Quota: 10,000 free units per day. Reading 100 comments costs 1 unit, so the
full dataset needs under 100 units. Searches cost 100 units each: channel
discovery and name look-ups used about 2,300 units in the last run.

## 3. Collect the data

```bat
python find_videos.py      :: channels.csv -> videos.csv (12 review videos per market)
```

Open `data/channels_resolved.csv` and check every channel is the right one,
then open `videos.csv` with your market's teammate: remove videos that are not
phone reviews, fix a brand, or add a video by hand (`market, video_id, brand`).

```bat
python collect.py          :: videos.csv -> data/raw_comments.csv + data/data_card.md
```

If it stops (quota, network, Ctrl+C), run it again: finished videos are kept.
`python collect.py --market nepal` runs one market only.

### What is in `data/raw_comments.csv`

| column | meaning |
| --- | --- |
| comment_id | YouTube ID of the comment (unique) |
| market, region, macro_region | assigned by the channel, as in the proposal |
| channel, video_id, video_title, brand | the review video; brand comes from its title |
| text | the comment, whitespace normalised, otherwise untouched |
| published_at, like_count, reply_count | metadata |
| is_reply, parent_id | replies are kept and flagged |
| dup_text_in_video | same text already seen in that video (spam candidate) |

Author names and author channel IDs are never stored. API errors (HTTP 403,
comments disabled, quota) go to `data/logs/errors.csv`, never into the data,
so the "HttpError" noise we cleaned in Lab 2 does not appear here.

### Or run it on GitHub (no key on your computer)

Add the key once as a repo secret: *Settings -> Secrets and variables -> Actions
-> New repository secret*, name `YOUTUBE_API_KEY`. Then in the *Actions* tab run
**Collect YouTube comments** with `step = find`, review the `videos.csv` it
commits, and run it again with `step = collect`. Results are committed to the repo.

### Model-assisted annotation

`python prelabel.py` (or the workflow with `step = prelabel`) runs XLM-T on every
customer comment and writes `data/xlmt_labels.csv`: suggestions for the
labelling sheets and silver labels for training the classical models. They are
never used to evaluate. Needs `pip install -r requirements-models.txt`
(about 27 minutes on 2 CPUs).

## 4. Labels, models and scores (reproduce the report)

| file | what it holds |
| --- | --- |
| `data/comments_full.csv` | the 7,952 customer comments with detected language and XLM-T label |
| `data/labels/test_800.csv` | the 800 test comments (200 per market) with the final label and who labelled it |
| `data/labels/calibration_40.csv` | the 40 calibration comments with two independent labels (kappa = .83) |
| `data/clean_comments.csv` | output of `src/preprocess.py`: clean text, tokens, aspects |
| `data/scored_comments.csv` | clean comments with the sentiment of the final model |

```bat
pip install -r requirements-models.txt
python -m spacy download en_core_web_sm
python -m spacy download es_core_news_sm
python pipeline.py          :: clean + aspects -> sentiment -> outputs/reputation_scores.csv + Figures 4-6
python train_models.py      :: Table 5, Figures 2-3, results by market, saved models (outputs/models)
python make_table6.py       :: Table 6 with the final model
```

| module | owner | what it does |
| --- | --- | --- |
| `src/preprocess.py` | Aakash | `clean_text`, `tokens` (spaCy lemmas, negations kept), `aspects` (7 bilingual dictionaries), `preprocess(df)` |
| `train_models.py` | Bibidh | VADER, Naive Bayes (BoW, TF-IDF), logistic regression, linear SVM, KNN trained on silver labels with 5-fold CV; XLM-T zero-shot; all tested on the 800 labels |
| `src/model.py` | Bibidh | final model (XLM-T): `predict(texts) -> labels` |
| `src/scores.py` | Moses | `reputation_scores(df)` with R = (P - N) / T and `plot_all(scores, out_dir)` |

## 5. The application

```bat
pip install -r requirements-app.txt
pip install -r requirements-models.txt   :: optional: XLM-T; without it the app uses VADER
streamlit run app.py
```

Tabs: classify any comment (any language, emojis, empty or very long input),
explore the data by market and brand, and see the reputation scores and
figures. Every input in `src/table6_cases.py` is tested in `tests/test_inputs.py`;
XLM-T answers 17 of the 18 cases correctly (`outputs/table6.md`), the only
miss being sarcasm.

## Folder structure

```
channels.csv           channels per market (input of find_videos.py)
videos.csv             selected videos (input of collect.py)
find_videos.py         step 1: discover channels and select review videos
collect.py             step 2: download comments, exclude reviewer replies
prelabel.py            XLM-T suggestions and silver labels
pipeline.py            classify(text) and the full pipeline
train_models.py        model comparison for the report
make_table6.py         report Table 6
app.py                 Streamlit interface
src/config.py          markets, brands, targets, paths
src/youtube_client.py  API wrapper with quota count, retries and error log
src/utils.py           brand detection, review-title filter, helpers
src/preprocess.py      cleaning, lemmatization, aspect tagging
src/model.py           final model (XLM-T); src/baseline.py: VADER fallback
src/scores.py          reputation scores and Figures 4-6
tests/                 35 offline tests with a fake API and odd inputs
data/                  comments, labels and data card
outputs/               results tables, figures and saved models
docs/                  final report (PDF and Word) and slides (PDF)
```
