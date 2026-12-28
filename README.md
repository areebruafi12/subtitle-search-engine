# Subtitle search engine

Reads SRT and VTT files from a ZIP, including nested ZIPs, without extracting them to disk. The default archive is ../data.zip. Each file is decoded as UTF-8, cleaned, lemmatized with NLTK WordNet, and kept if it has at least 500 word tokens. A TF-IDF index and cosine similarity rank nonzero matches. Archive paths use !/ to mark ZIP boundaries.

## Setup

Use Python with pandas, scikit-learn, nltk and the NLTK WordNet corpus available. Dependencies are listed in requirements.txt. If needed: `python -m pip install -r requirements.txt` and `python -m nltk.downloader wordnet`.

## Run

From the project folder: `python search_engine.py` for interactive search. Enter a blank query to exit. For a single search: `python search_engine.py --query "your words" --top-k 5`. Use `--archive PATH` to select another ZIP. The index is built once per run and the results include file names, archive paths and similarity scores.

## Streamlit app

From the project folder, run `streamlit run app.py`. Upload a ZIP or use local data.zip in the project or parent folder. Indexes are kept in the current session. If WordNet is missing, the app downloads the NLTK WordNet corpus at startup. Without a bundled data.zip, a deployed app requires visitors to upload their own ZIP.
