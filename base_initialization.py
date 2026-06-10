import os
import pickle
from typing import Final

# for Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import chromadb
from tqdm import tqdm

# Params
DEVICE = os.getenv('DEVICE', "cpu")
EMBEDDING_MODEL: Final = "deepvk/USER-bge-m3"
SPLITS_PATH: Final = './splits'
CHROMA_PATH: Final = './chroma_db'
TEST_COLLECTION_NAME = 'D401'

embedding = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL, model_kwargs={"device": DEVICE}
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")

collections = chroma_client.list_collections()
collection_names = [collection.name for collection in collections]
if collection_names:
    for name in collection_names:
        print(f"Existing collection: {name}")
        try:
            if name == TEST_COLLECTION_NAME:
                print(f"Attempting to delete collection: {name}")
                chroma_client.delete_collection(name=name)
                print(f"Collection '{name}' deleted successfully.")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
else:
    print("No ChromaDB collection is present")


# Load test splits (148)
try:
    with open(f"{SPLITS_PATH}/splits.pkl", 'rb') as s:
        splits = pickle.load(s)
except FileNotFoundError:
    logger.info(f'Splits data not found, exit')
    sys.exit(1)

# Create the vector store
vector_store = Chroma(
    client=chroma_client,
    collection_name=TEST_COLLECTION_NAME,
    embedding_function=embedding,
)

# Add documents
print("Add items to vector store:")
for split in tqdm(splits):
    try:
        split_id = split.metadata.get('id')
        vector_store.add_documents(documents=[split], ids=[split_id])
    except Exception as e:
        print(f"An unexpected error occurred: {e}\nExit")
        sys.exit(1)

print()

# Test
collections = chroma_client.list_collections()
if collections:
    for coll in collections:
        print(f"Existing collection: {coll.name}, Vectors: {coll.count()}")

