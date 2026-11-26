from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import chroma
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
load_dotenv()

class VectorStoreBuilder:
    def __init__(self, csv_path: str, persist_dir: str="chroma_db"):
        self.csv_path = csv_path
        self.persist_dir = persist_dir
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


    def build_and_save_vector_store(self):
        # Load the CSV file
        loader = CSVLoader(file_path=self.csv_path, encoding='utf-8')
        documents = loader.load()

        # Split the documents into smaller chunks
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        split_documents = text_splitter.split_documents(documents)

        # Create a Chroma vector store from the split documents
        db = chroma.Chroma.from_documents(
            split_documents,
            self.embeddings,
            persist_directory=self.persist_dir
        )

        # Persist the vector store to disk
        db.persist()


    def load_vector_store(self):

        return chroma.Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embeddings  
)








