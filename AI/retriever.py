from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

db_location = './medical_db_chroma'
embeddings = OllamaEmbeddings(model='mxbai-embed-large')

vector_store = Chroma(
    collection_name='medical_data',
    persist_directory=db_location,
    embedding_function=embeddings
)

retriever = vector_store.as_retriever(search_kwargs={'k': 1})

def retrieving(query: str):
    """Retrieve relevant medical information based on the query."""
    return retriever.get_relevant_documents(query)
