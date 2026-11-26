from src.vector_store import VectorStoreBuilder
from src.recommender import AnimeRecommender
from config.config import GROQ_API_KEY, MODEL_NAME
from utils import logger
from utils.logger import get_logger
from utils.custom_exception import CustomException
from dotenv import load_dotenv

load_dotenv()
logger = get_logger(__name__)

class AnimeRecommendationPipeline:
    def __init__(self, csv_path: str, persist_dir: str = "chroma_db"):
        self.vector_store_builder = VectorStoreBuilder(csv_path, persist_dir)
        self.recommender = None

    def setup(self):
        try:
            # Build and save the vector store
            self.vector_store_builder.build_and_save_vector_store()
            logger.info("Vector store built and saved successfully.")

            # Load the vector store
            vector_store = self.vector_store_builder.load_vector_store()
            logger.info("Vector store loaded successfully.")

            # Initialize the AnimeRecommender with the loaded vector store
            self.recommender = AnimeRecommender(
                retriever=vector_store.as_retriever(),
                api_key=GROQ_API_KEY,
                model_name=MODEL_NAME
            )
            logger.info("AnimeRecommender initialized successfully.")
        except Exception as e:
            logger.error(f"Error during pipeline setup: {e}")
            raise CustomException(e)

    def get_recommendations(self, question: str):
        if not self.recommender:
            raise CustomException("Recommender is not initialized. Call setup() first.")
        try:
            recommendations, source_documents = self.recommender.get_recommendations(question)
            logger.info("Recommendations retrieved successfully.")
            return recommendations, source_documents
        except Exception as e:
            logger.error(f"Error while getting recommendations: {e}")
            raise CustomException(e) 