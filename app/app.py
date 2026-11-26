from pathlib import Path

import streamlit as st
from src.data_loader import AnimeDataLoader
from pipeline.pipeline import AnimeRecommendationPipeline
from dotenv import load_dotenv

st.set_page_config(page_title="Anime Recommender", layout="wide")

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def init_pipeline():
    original_csv = PROJECT_ROOT / "data" / "anime_with_synopsis.csv"
    processed_csv = PROJECT_ROOT / "data" / "anime_updated.csv"
    persist_dir = PROJECT_ROOT / "chroma_db"

    loader = AnimeDataLoader(str(original_csv), str(processed_csv))
    processed_csv_path = loader.load_and_process()
    pipeline = AnimeRecommendationPipeline(processed_csv_path, str(persist_dir))
    pipeline.setup()
    return pipeline


with st.spinner("Preparing anime recommendations..."):
    pipeline = init_pipeline()

st.title("Anime Recommender System")

query = st.text_input("Enter your anime prefernces eg. : light hearted anime with school settings")
if query:
    with st.spinner("Fetching recommendations for you....."):
        response, _ = pipeline.get_recommendations(query)
        st.markdown("### Recommendations")
        st.write(response)


