from vectore_store_chromadb import VectoreStore
from pdf_loader import generate_embeddings


class RagRetriever:

    def __init__(self, vectordb : VectoreStore ):
        ## Initialize 
        #self.vectoredb = VectoreStore("resume_collection")
        self.vectoredb = VectoreStore()


    
    def retrieve (self, query: str, top_k: int=2, score_threshold : float=-0.5):
        ## Retrieve relevant documents for the given query

        query_embeddings = generate_embeddings("all-MiniLM-L6-v2", sentences=[query])

        ## Search in vectore store
        try:
            results = self.vectoredb.collection_db.query(query_embeddings= query_embeddings, n_results = top_k)
            #print("DETAILS::", type(results), len(results), "KEYS:", results.keys())

            print("RESSS: ", results, "\n", "RESS 0 ", results['documents'])
            print("RESSS METADATA: ", results['documents'][0], results['metadatas'][0])

            retrieved_results = []
            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                ids = results['ids'][0]
                distances = results['distances'][0]

                for i , (doc, metadata, doc_id, distance) in enumerate(zip(documents,metadatas, ids, distances)):
                    ## Calculate similarity score
                    similarity_score = 1- distance
                    print(f"Doc ID: {doc_id}, Distance: {distance}, Similarity Score: {similarity_score}")
                    if similarity_score >= score_threshold:
                        retrieved_results.append({'id': doc_id, 'content': doc, 'metadata': metadata, 
                                                  'distance': distance, 'similarity_score':similarity_score, 'rank': i+1})
                        
                print(f"Found {len(retrieved_results) } after filtering")
            else:
                print("No resume found")



            return retrieved_results
        
        except Exception as e :
            raise Exception(f"Document not found {e}")
        
    

# rag_retriever = RagRetriever(VectoreStore)
# results = rag_retriever.retrieve("Give me 3 resume of Data Science")
# print("results",results)
