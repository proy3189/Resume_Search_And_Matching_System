from langchain_community.document_loaders import PyPDFLoader, PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from vectore_store_chromadb import *
import re


## Load all pdf files from directory

def load_pdf_from_directory () -> str:
    directory_path = ("../../resumes_pdfs")
    loader = PyPDFDirectoryLoader("resumes_pdfs/")

    loaded_documents = loader.load()
    print("loaded_documents", type(loaded_documents), loaded_documents)
    #print("#############")

    for doc in loaded_documents:
        #print("LOADED DOC::", type (doc), doc.page_content)
        # Extract name and email using regex
        name_match = re.search(r"Name:\s*(.+)", doc.page_content)
        email_match = re.search(r"Email:\s*(.+)", doc.page_content)
        phone_match = re.search(r"Phone:\s*(.+)", doc.page_content)


        name = name_match.group(1).strip() if name_match else None
        email = email_match.group(1).strip() if email_match else None
        phone = phone_match.group(1).strip() if phone_match else None

        doc.metadata["name"] = name
        doc.metadata["email"] = email
        doc.metadata["phone"] = phone
        doc.metadata["file_type"] = "pdf"
        #print("METADATA::", doc.metadata)

    
    #print("all_documents::", "####", loaded_documents[0])

    ## Chunk the resume text into small sections
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=50)
    texts_chunks = text_splitter.split_documents(loaded_documents)
    #print("TEXT::",type(texts_chunks),  texts_chunks[0])

    return texts_chunks


def generate_embeddings(model_name : str, sentences: str ) -> np.ndarray:
    ## Load Sentence Transformer model ##
    try:
        print("Loading embedding model::", model_name)
        ## Hugging face pretrained sentence transformer model ##
        model = SentenceTransformer(model_name)

        
        ## Calculate embeddings
        embeddings = model.encode(sentences)

        print("ST Model loaded successfully. Embedding dimension:", embeddings.shape)
    except Exception as e :
        raise Exception(f"Error loading model: {model_name}")
    
    return embeddings
    

texts_chunks = load_pdf_from_directory ()

sentence = [doc.page_content for doc in texts_chunks]
#print("SENTENCE::", type(sentence), len(sentence), sentence[0])
vec_embeddings = generate_embeddings("all-MiniLM-L6-v2", sentences=sentence)
#print("Vector embeddings::",type(vec_embeddings), type(texts_chunks),  vec_embeddings)


vec = VectoreStore()
vec.chroma_client.delete_collection(name="resume_collection")
vec._initialize_chromadb()
vec.add_documents(texts_chunks, vec_embeddings)

# Access the collection from your PersistentClient
collection = vec.chroma_client.get_collection("resume_collection")

# Get all stored documents and embeddings
data = collection.get(include=["documents", "embeddings", "metadatas"])

# Print documents
# print("Documents stored:")
# for i, doc in enumerate(data['documents']):
#     print(f"{i}: {doc}")

# # Print first 5 values of embeddings for brevity
# print("\nEmbeddings stored (first 5 values each):")
# for i, emb in enumerate(data['embeddings']):
#     print(f"{i}: {emb[:5]}")

# Optional: view IDs and metadata
#print("\nIDs:", data['ids'])
#print("\nMetadata:", data['metadatas'])
