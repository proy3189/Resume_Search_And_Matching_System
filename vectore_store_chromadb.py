import os
import chromadb

class VectoreStore:

    # def __init__(self, collection_name : str = "resume_collection", persistent_directory : str="./data_storage"):
    #     "Stores Embeddings in Chromadb Vectore Store"
    #     self.collection_name = collection_name
    #     self.collection_db = None
    #     self.persistent_dir = persistent_directory
    #     self._initialize_chromadb()

    def __init__(self):
        "Stores Embeddings in Chromadb Vectore Store"
        self._initialize_chromadb()


    def _initialize_chromadb(self):
        self.collection_name = "resume_collection"
        self.collection_db = None
        self.persistent_dir = "./data_storage"
        try :
            "Intialize chromadb"
            os.makedirs(self.persistent_dir, exist_ok=True)
            self.chroma_client = chromadb.PersistentClient(path=self.persistent_dir)
            self.collection_db = self.chroma_client.get_or_create_collection(name=self.collection_name,metadata = {"description": "Resume embeddings for RAG"})
            print(f"Vectore store initialized. Collection name is {self.collection_name} and total documents inside collections are : {self.collection_db.count()}")

        except Exception as e:
            raise Exception (f"Error initializing Chroma DB vectore store {e}")
        
    
    def add_documents(self,document_chunks, embeddings):
        ## Add documents and their embeddings to the vector store
        ids =[]
        metadatas = []
        documents_list =[]
        #print("Adding documents to vectore store...", document_chunks, type(document_chunks), len(document_chunks))

        for i, (doc, embed) in enumerate(zip(document_chunks, embeddings)):
            ids.append(str(i))
            #print("DOCUM::", i , doc)

            ## Prepare metadata
            metadata= dict(doc.metadata)
            #print("METADATA BEFORE::", metadata)
            metadata['doc_index'] = i
            metadata['content_length']= len(doc.page_content)
            metadatas.append(metadata)

            documents_list.append(doc.page_content)
        #print("FINAL METADATA::", metadatas)
        try:
            self.collection_db.add(ids=ids, metadatas=metadatas, embeddings=embeddings.tolist(), documents = documents_list)
            print(f"Successfully added {len(documents_list)} documents to vectore DB")
            print(f"Total documents in {self.collection_name} are {self.collection_db.count()}")            
        except Exception as e:
            raise(f"Error adding documents {e}")
        

# vec = VectoreStore("resume_collection", "./data_storage")
# vec._initialize_chromadb()





