import uuid
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient, models
from app.config import settings

client = QdrantClient(path=settings.qdrant_path)
embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.embedding_model,
    google_api_key=settings.google_api_key,
)

def init_collection():
    if not client.collection_exists(settings.collection_name):
        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config=models.VectorParams(
                size=3072,
                distance=models.Distance.COSINE,
            ),
        )

def ingest_pdf(file_path: str) -> int:
    init_collection()
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(docs)

    texts = [c.page_content for c in chunks]
    vectors = embeddings.embed_documents(texts)

    points = []
    for idx, chunk in enumerate(chunks):
        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vectors[idx],
                payload={
                    "text": chunk.page_content,
                    "source": chunk.metadata.get("source", file_path),
                    "page": chunk.metadata.get("page", 0) + 1,
                },
            )
        )

    client.upsert(collection_name=settings.collection_name, points=points)
    return len(points)