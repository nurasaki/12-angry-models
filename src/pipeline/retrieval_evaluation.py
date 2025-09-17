import logging
import json
from datetime import datetime
from termcolor import cprint

from src.utils.files import load_json_file, save_json_file
from src.evaluation.retrieval import (
    get_embeddings,
    get_row_indices,
    compute_top_k_retrievals,
    compute_retrieval_positions,
    compute_recall_at_k
)


class RetrievalEvaluationPipeline:


    def __init__(self, model, 
                 ds_queries, 
                 ds_docs,
                 query_col:str = "question", 
                 docs_col:str = "page_content",
                 query_doc_id_col:str = "doc_id",
                 docs_doc_id_col:str = "doc_id",
                 queries_prompt: str | None = None,
                 docs_prompt: str | None = None,
                 Ks: list = [1,3,5,10,25,50,100],
                 save_path: str = "retrieval_evaluation_results.json",

    ):

        logging.info("Initializing Retrieval Evaluation Pipeline...")

        
        # ==============================================================================
        # Load Datasets
        # ==============================================================================
        logging.info("Loading datasets...")
        self.ds_queries = ds_queries
        # self.ds_queries = ds_queries.shuffle(seed=42).select(range(300))
        logging.info(f"Queries dataset loaded with {len(self.ds_queries)} entries.")

        self.ds_docs = ds_docs
        # self.ds_docs = ds_docs.shuffle(seed=42).select(range(300)) ==> ERROR: sampling docs_ids may lead to missing ids in the queries set
        logging.info(f"Documents dataset loaded with {len(self.ds_docs)} entries.")


        # Initialize configuration, LLM, and dataloader
        self.model = model
        logging.info(f"Model initialized: {self.model}")


        # Evaluation columns
        self.query_col = query_col
        self.docs_col = docs_col
        self.queries_prompt = queries_prompt
        self.docs_prompt = docs_prompt

        self.Ks = Ks
        self.save_path = save_path

        # Define document ID columns to match queries to documents
        self.docs_doc_id_col = docs_doc_id_col
        self.query_doc_id_col = query_doc_id_col


    def run(self):

        logging.info("Running Retrieval Evaluation Pipeline...")

        # ==============================================================================
        # Compute embeddings
        # ==============================================================================
        # Compute embeddings for the questions in the dataset
        logging.info("Computing dataset embeddings...")
        embeddings_query = get_embeddings(self.ds_queries, col=self.query_col, prompt=self.queries_prompt, model=self.model)
        embeddings_docs = get_embeddings(self.ds_docs, col=self.docs_col, prompt=self.docs_prompt, model=self.model)


        # ==============================================================================
        # Compute top-K retrievals scores
        # ==============================================================================
        logging.info("Computing Recall@K scores...")
        max_K = max(self.Ks)
        top_k = compute_top_k_retrievals(embeddings_query, embeddings_docs, top_k=max_K)
        # top_k.shape # >>> (num_queries, max_K) =>  num_queries ~ ds.shape[0] ~ ds.embeddings.shape[0]

        # Get the row indices of the documents in the vectorstore index
        logging.info("Getting row indices for document retrieval...")
        row_indices = get_row_indices(self.ds_docs[self.docs_doc_id_col], self.ds_queries[self.query_doc_id_col])

        # Compute retrieval positions
        logging.info("Computing retrieval positions...")
        positions = compute_retrieval_positions(top_k, row_indices, max_K=max_K)

        # Compute Recall@K scores
        logging.info("Computing Recall@K metrics...")
        recall_at_k = compute_recall_at_k(positions, Ks=self.Ks)


        # ==============================================================================
        # Save results
        # ==============================================================================
        save_json_file(recall_at_k, self.save_path)

