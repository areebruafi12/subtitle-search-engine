'''Subtitle Search UI.'''
import hashlib
import io
import zipfile
from pathlib import Path
import nltk
import streamlit as st
from nltk.stem import WordNetLemmatizer
from search_engine import build_index, search


from html import escape

st.set_page_config(page_title="Subtitle Search", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")
st.markdown('''
<style>
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:4.6rem}
.banner{background:radial-gradient(ellipse at 100% 0%,#175557,transparent 62%),linear-gradient(115deg,#202041,#121829);padding:clamp(22px,4vw,44px);border-radius:20px;color:white;border:1px solid #434866;margin-bottom:6px}
.banner h1{font-size:clamp(32px,4.5vw,54px);letter-spacing:-.045em;padding:0;color:#fff;line-height:1.1}
.banner h1 span{color:#83ead2}
.banner .byline{margin:12px 0 24px;color:#d1d8eb;font-size:16px}
.stats{display:flex;gap:10px;flex-wrap:wrap}
.stats span{background:#ffffff0e;border:1px solid #ffffff32;padding:6px 13px;border-radius:9px;color:#e6efff;font-size:14px}
[data-testid="stForm"]{border-radius:16px;padding:1.3rem;border:1px solid #8088ac55}
[data-testid="stFormSubmitButton"] button{background:#5344c7;color:white;border:none;border-radius:9px;font-weight:600}
[data-testid="stFormSubmitButton"] button:hover{background:#6757e0}
[data-testid="stFormSubmitButton"] button:disabled{opacity:.55}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #838cac80;border-radius:12px}
.match{display:flex;align-items:center;gap:14px;flex-wrap:wrap;overflow-wrap:anywhere}
.match b{flex:1;min-width:120px}
.match span{background:#45c6ad22;border-radius:8px;padding:5px 10px;font-size:14px;font-variant-numeric:tabular-nums}
@media(max-width:640px){[data-testid="stMainBlockContainer"]{padding:4rem 1rem 2rem}.stats{gap:5px}.stats span{padding:5px 8px;font-size:12px}}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def ensure_wordnet():
    try:
        WordNetLemmatizer().lemmatize('tests')
    except LookupError:
        if not nltk.download('wordnet', quiet=True):
            raise RuntimeError('Could not download NLTK WordNet.')
        WordNetLemmatizer().lemmatize('tests')


with st.sidebar:
    st.subheader("Subtitle library")
    uploaded = st.file_uploader("Upload a ZIP", type=["zip"])
    st.caption("SRT and VTT files, including nested ZIPs. Each file needs at least 500 words.")
project = Path(__file__).resolve().parent
local = next((p for p in (project / 'data.zip', project.parent / 'data.zip') if p.is_file()), None)
if uploaded is not None:
    raw, label = uploaded.getvalue(), uploaded.name
    
elif local is not None:
    raw, label = local.read_bytes(), local.name
    st.sidebar.caption('Using data.zip')

else:
    raw = None

ready = raw is not None
if ready:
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
    folders = df.file_path.str.split('!/', n=1).str[-1].str.rpartition('/')[0].str.rstrip('!')
    folders = folders.replace('', 'Root')
    choices = sorted(folders.unique())
else:
    choices = []

with st.sidebar:
    st.divider()
    st.subheader("Search filters")
    folder = st.selectbox("Collection", [None] + choices, format_func=lambda x: x or "All collections", disabled=not ready)
    top_k = st.slider("Top results", 1, 50, 5)
    cutoff = st.slider("Minimum similarity", 0.0, 1.0, 0.0, 0.01, format="%.2f")
    table = st.toggle("Table view")

if ready:
    active = df if folder is None else df.loc[folders == folder]
    stats = f'<span>{len(active):,} files</span><span>{len(choices):,} collections</span><span>{matrix.shape[1]:,} terms</span>'
else:
    stats = '<span>No collection loaded</span>'

st.markdown(f'''<div class="banner"><h1>Subtitle <span>Search</span></h1>
<div class="byline">Find movies and TV episodes by a line, a name or a phrase.</div>
<div class="stats">{stats}</div></div>''', unsafe_allow_html=True)

with st.form('search_form'):
    left, right = st.columns([5, 1], vertical_alignment="bottom")
    query = left.text_input("Search subtitles", placeholder="Enter a line of dialogue or a character name")
    with right:
        submitted = st.form_submit_button("Search", type="primary", use_container_width=True, disabled=not ready)

if not ready:
    st.info("Open the sidebar and upload a subtitle ZIP to start searching.")
elif submitted and not query.strip():
    st.warning("Enter a search term.")
elif query.strip():
    subset = matrix if folder is None else matrix[active.index.to_numpy()]
    results = search(active, vectorizer, subset, query, top_k)
    results = results.loc[results.similarity >= cutoff]
    if results.empty:
        st.info("No matches. Try a different word or lower the minimum similarity.")
    else:
        st.subheader("Search results")
        if table:
            st.dataframe(results.rename(columns={"file_name":"Subtitle", "file_path":"Path", "similarity":"Cosine similarity"}), hide_index=True, use_container_width=True)
        else:
            for number, row in enumerate(results.itertuples(), 1):
                with st.container(border=True):
                    st.markdown(f'<div class="match"><strong>{number:02}</strong><b>{escape(row.file_name)}</b><span>Cosine similarity {row.similarity:.4f}</span></div>', unsafe_allow_html=True)
                    with st.expander("Subtitle preview"):
                        st.code(row.file_path, language=None)
                        st.text(df.loc[row.Index, "file_content"][:1200])
