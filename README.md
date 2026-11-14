# Mining Competitive Insights from YouTube Reviews

BAM-3034 Sentiment Analysis & Text Mining - Sebastian, Aakash, Bibidh, Wesley.

The pipeline turns YouTube comments on smartphone reviews from India, Nepal,
Latin America (Colombia and Mexico) and Nigeria into reputation scores by brand,
aspect and market. Current data: 7,952 customer comments from 52 videos and 23
channels (data/raw_comments.csv), with XLM-T suggestions in data/xlmt_labels.csv.

```
collect (Sebastian) -> clean + aspects (Aakash) -> sentiment (Bibidh) -> scores + charts (Wesley)
find_videos.py         src/preprocess.py           src/model.py          src/scores.py
collect.py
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
hand-labelling sheets and silver labels for training. Never use them to evaluate.
Needs `pip install -r requirements-models.txt` (about 27 minutes on 2 CPUs).

## 4. Contracts for the other stages

Create your module in `src/` with these functions and `pipeline.py` will call it:

| file | owner | function |
| --- | --- | --- |
| `src/preprocess.py` | Aakash | `clean_text(text: str) -> str` and `preprocess(df) -> df` adding `clean_text`, `lang`, `aspects` |
| `src/model.py` | Bibidh | `predict(texts: list[str]) -> list[str]` returning `positive`, `negative` or `neutral` |
| `src/scores.py` | Wesley | `reputation_scores(df) -> df` and `plot_all(scores, out_dir)` |

```bat
python pipeline.py                                   :: whole pipeline
python pipeline.py --text "battery is great, camera is bad"   :: classify one comment
```

## 5. The application and report Table 6

```bat
pip install -r requirements-app.txt
streamlit run app.py          :: classify a comment, explore the data, see the scores
python make_table6.py         :: writes outputs/table6.md for the report
```

Until `src/model.py` exists the app uses a temporary VADER baseline
(`src/baseline.py`); it switches to Bibidh's model automatically. Every input
in `src/table6_cases.py` (empty, None, emojis only, a URL, 16,000 characters,
Spanish, code-mixed, sarcasm...) is tested in `tests/test_inputs.py`, which is
the evidence for the rubric line "works for all the inputs". Run
`make_table6.py` again with the final model before writing the report.

## 6. Put it on GitHub

1. On <https://github.com/new> create a **private** repo, e.g. `bam3034-youtube-reviews`, without a README.
2. In this folder:

```bat
git init
git add .
git commit -m "Data collection: YouTube API client, video finder and comment collector"
git branch -M main
git remote add origin https://github.com/<your-user>/bam3034-youtube-reviews.git
git push -u origin main
```

3. *Settings -> Collaborators* and invite Aakash, Bibidh and Wesley.

Each member works on a branch (`git checkout -b aakash-preprocess`) and opens a
pull request into `main`.

## Folder structure

```
channels.csv           channels per market: name, @handle or channel ID (input of find_videos.py)
videos.csv             reviewed list of videos (input of collect.py)
find_videos.py         step 1
collect.py             step 2
pipeline.py            application logic: classify(text) and run_pipeline()
app.py                 Streamlit interface
make_table6.py         report Table 6 from the current classifier
src/config.py          markets, brands, targets, paths
src/youtube_client.py  API wrapper with quota count, retries and error log
src/utils.py           brand detection, review-title filter, helpers
tests/                 offline tests with a fake API
data/                  outputs (raw/ and logs/ are not committed)
```
