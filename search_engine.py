'''Search subtitle archives using TF-IDF and cosine similarity.'''
import argparse
import io
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath
from functools import lru_cache

import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LEMMATIZER = WordNetLemmatizer()
lemma = lru_cache(maxsize=50000)(LEMMATIZER.lemmatize)
TAGS = re.compile(r'<[^>]+>')
WORDS = re.compile(r'[a-z]+')


def clean_text(value):
    '''Apply identical normalization to subtitle text and queries.'''
    words = WORDS.findall(TAGS.sub(' ', value).lower())
    return ' '.join(lemma(word) for word in words)


def iter_subtitles(archive, prefix):
    '''Read SRT/VTT files, including files inside nested ZIP archives.'''
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            path = f'{prefix}!/{name}'
            if name.lower().endswith('.zip'):
                try:
                    yield from iter_subtitles(io.BytesIO(zf.read(info)), path)
                except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
                    print(f'Skipping {path}: {exc}', file=sys.stderr)
            elif name.lower().endswith(('.srt', '.vtt')):
                try:
                    content = zf.read(info).decode('utf-8-sig', errors='replace')
                except (RuntimeError, OSError) as exc:
                    print(f'Skipping {path}: {exc}', file=sys.stderr)
                    continue
                yield {'file_name': PurePosixPath(name).name, 'file_path': path, 'file_content': content}


def build_index(archive, label=None):
    '''Load, clean, filter and vectorize subtitle documents.'''
    columns = ['file_name', 'file_path', 'file_content']
    df = pd.DataFrame(list(iter_subtitles(archive, str(label or archive))), columns=columns)
    if df.empty:
        raise ValueError('No subtitle files found in the archive.')
    df['clean_content'] = df['file_content'].map(clean_text)
    df['word_count'] = df['clean_content'].str.split().str.len()
    df = df.loc[df['word_count'] >= 500].reset_index(drop=True)
    if df.empty:
        raise ValueError('No subtitles contain at least 500 word tokens.')
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(df['clean_content'])
    return df, vectorizer, matrix


def search(df, vectorizer, matrix, query, top_k=5):
    '''Rank nonzero matches against the fitted corpus vocabulary and IDF.'''
    if top_k < 1:
        raise ValueError('top_k must be positive')
    cleaned = clean_text(query)
    if not cleaned:
        return pd.DataFrame(columns=['file_name', 'file_path', 'similarity'])
    scores = cosine_similarity(vectorizer.transform([cleaned]), matrix).ravel()
    ranked = df.assign(similarity=scores)
    ranked = ranked.loc[ranked['similarity'] > 0].sort_values('similarity', ascending=False)
    return ranked[['file_name', 'file_path', 'similarity']].head(top_k)


def main():
    parser = argparse.ArgumentParser(description='Search subtitle ZIP archives')
    default_archive = Path(__file__).resolve().parent.parent / 'data.zip'
    parser.add_argument('--archive', type=Path, default=default_archive, help='ZIP archive path')
    parser.add_argument('--query', help='Search once; omit for interactive search')
    parser.add_argument('--top-k', type=int, default=5, help='Maximum number of results')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    try:
        df, vectorizer, matrix = build_index(args.archive)
    except LookupError:
        print('NLTK WordNet data is missing. Install it with nltk.download before running.', file=sys.stderr)
        return 1
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f'Cannot build index: {exc}', file=sys.stderr)
        return 1
    print(f'Indexed {len(df)} subtitle files from {args.archive}')

    def show(query):
        results = search(df, vectorizer, matrix, query, args.top_k)
        if results.empty:
            print('No matching subtitles.')
        else:
            print(results.to_string(index=False))

    if args.query is not None:
        show(args.query)
        return 0
    print('Enter a query; blank input exits.')
    while True:
        try:
            query = input('Search: ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            break
        show(query)
    return 0


if __name__ == '__main__':
    sys.exit(main())
