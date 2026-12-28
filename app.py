'''Subtitle Search UI.'''
import hashlib
import io
import zipfile
from pathlib import Path
import nltk
import streamlit as st
from nltk.stem import WordNetLemmatizer
from search_engine import build_index, search

st.set_page_config(page_title='Subtitle Search', page_icon=':mag:')
st.title('Subtitle Search')
st.write('Find subtitle files using TF-IDF and cosine similarity.')

@st.cache_resource
def ensure_wordnet():
    try:
        WordNetLemmatizer().lemmatize('tests')
    except LookupError:
        if not nltk.download('wordnet', quiet=True):
            raise RuntimeError('Could not download NLTK WordNet.')
        WordNetLemmatizer().lemmatize('tests')

uploaded = st.file_uploader('Upload a subtitle ZIP', type=['zip'])
project = Path(__file__).resolve().parent
local = next((p for p in (project / 'data.zip', project.parent / 'data.zip') if p.is_file()), None)
if uploaded is not None:
    raw, label = uploaded.getvalue(), uploaded.name
    st.caption(f'Using uploaded archive: {label}')
elif local is not None:
    raw, label = local.read_bytes(), local.name
    st.caption(f'Using local archive: {local}')
else:
    st.info('Upload a ZIP to begin.')
    st.stop()

key = (label, hashlib.sha256(raw).hexdigest())
if st.session_state.get('archive_key') != key:
    try:
        with st.spinner('Preparing the subtitle index...'):
            ensure_wordnet()
            index = build_index(io.BytesIO(raw), label)
        st.session_state['index'] = index
        st.session_state['archive_key'] = key
    except (LookupError, RuntimeError, OSError, ValueError, zipfile.BadZipFile) as exc:
        st.error(f'Could not build the index: {exc}')
        st.stop()

df, vectorizer, matrix = st.session_state['index']
st.caption(f'Indexed {len(df)} subtitle files with at least 500 words.')
with st.form('search_form'):
    query = st.text_input('Search query', placeholder='Enter words or a phrase')
    top_k = st.number_input('Number of results', min_value=1, max_value=50, value=5, step=1)
    submitted = st.form_submit_button('Search', type='primary')

if submitted:
    if not query.strip():
        st.warning('Enter a search query.')
    else:
        results = search(df, vectorizer, matrix, query, int(top_k))
        if results.empty:
            st.info('No matching subtitles found.')
        else:
            st.subheader(f'{len(results)} matches')
            for number, row in enumerate(results.itertuples(index=False), 1):
                with st.container(border=True):
                    st.text(f'{number}. {row.file_name}')
                    st.caption(f'Cosine similarity: {row.similarity:.4f}')
                    st.code(row.file_path, language=None)
                    content = df.loc[df['file_path'] == row.file_path, 'file_content'].iloc[0]
                    with st.expander('Subtitle preview'):
                        st.text(content[:1200])
