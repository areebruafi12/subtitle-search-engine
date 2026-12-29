'''Subtitle Search UI.'''
import hashlib
import io
import zipfile
from pathlib import Path
import nltk
import streamlit as st
from nltk.stem import WordNetLemmatizer
from search_engine import build_index, search

st.set_page_config(page_title="Subtitle Search", page_icon="🎬", layout="wide")
st.markdown('<style>[data-testid="stAppViewContainer"]{background:linear-gradient(115deg,rgba(5,8,18,.94),rgba(8,9,18,.77) 58%,rgba(32,7,16,.68)),url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=1600&q=80") center center/cover fixed;color:#f8f5f2}[data-testid="stHeader"]{background:transparent}[data-testid="stMainBlockContainer"]{max-width:1000px;padding-top:3rem;padding-bottom:4rem}[data-testid="stAppViewContainer"] p,[data-testid="stAppViewContainer"] label,[data-testid="stAppViewContainer"] h1,[data-testid="stAppViewContainer"] h2,[data-testid="stAppViewContainer"] h3{color:#f8f5f2}.hero{padding:2.2rem 2.4rem;margin-bottom:1.8rem;border:1px solid rgba(255,255,255,.17);border-radius:24px;background:linear-gradient(135deg,rgba(18,22,35,.88),rgba(50,16,26,.64));box-shadow:0 24px 70px rgba(0,0,0,.35);backdrop-filter:blur(12px)}.eyebrow{color:#ffb6a0;font-size:.75rem;font-weight:700;letter-spacing:.22em;text-transform:uppercase}.hero h1{font-size:clamp(2.5rem,5vw,4.6rem);line-height:1.05;letter-spacing:-.04em;margin:.8rem 0}.hero h1 span{color:#ffb199}.hero p{font-size:1.05rem;color:#e5dce0;max-width:38rem}.chips{display:flex;gap:.55rem;flex-wrap:wrap;margin-top:1.4rem}.chips span{border:1px solid rgba(255,255,255,.17);background:rgba(255,255,255,.06);border-radius:999px;padding:.45rem .8rem;color:#f7e8e4;font-size:.78rem}[data-testid="stFileUploader"],[data-testid="stForm"],[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(13,16,27,.82);border:1px solid rgba(255,255,255,.16);border-radius:18px;padding:1rem;backdrop-filter:blur(10px)}[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.06);border:1px dashed rgba(255,255,255,.25);border-radius:12px}button[kind="primary"]{background:linear-gradient(120deg,#d54a4c,#ef8061);border:0;border-radius:999px;color:white;font-weight:700}button[kind="primary"]:hover{filter:brightness(1.12)}[data-testid="stCaptionContainer"]{color:#d8cdd1}@media(max-width:600px){.hero{padding:1.5rem}.hero h1{font-size:2.5rem}}</style>', unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="eyebrow">🎬 &nbsp; SUBTITLE SEARCH</div><h1>Find the right<br><span>subtitle.</span></h1><p>Turn a line or phrase into a search across your subtitle collection.</p><div class="chips"><span>01 &nbsp; Upload a ZIP</span><span>02 &nbsp; Search a phrase</span><span>03 &nbsp; Explore matches</span></div><div style="margin-top:1.5rem;font-size:.72rem;opacity:.7"><a style="color:#f1d5cf" href="https://unsplash.com/@felixmooneeram">Background photo: Felix Mooneeram / Unsplash</a></div></div>', unsafe_allow_html=True)


@st.cache_resource
def ensure_wordnet():
    try:
        WordNetLemmatizer().lemmatize('tests')
    except LookupError:
        if not nltk.download('wordnet', quiet=True):
            raise RuntimeError('Could not download NLTK WordNet.')
        WordNetLemmatizer().lemmatize('tests')

st.markdown('<div class="eyebrow">01 / YOUR COLLECTION</div><h2>Start with your subtitles</h2><p>Upload a ZIP containing subtitle files, including nested ZIPs.</p>', unsafe_allow_html=True)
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
st.markdown('<div class="eyebrow">02 / FIND A MATCH</div><h2>What are you looking for?</h2><p>Enter words or a phrase. The closest subtitle files appear below.</p>', unsafe_allow_html=True)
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
