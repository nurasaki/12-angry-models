import os 
import logging
import numpy as np
from sentence_transformers.util import semantic_search


def get_embeddings(ds=None, col="", prompt=None, model=None, npy_path=""):

    if npy_path and os.path.exists(npy_path):
        logging.info(f"Loading embeddings from {npy_path}")
        embeddings = np.load(npy_path, prompt=prompt)
    
    else:
        
        logging.info(f"Computing embeddings for column '{col}'")
        embeddings = model.encode(ds[col], prompt=prompt)
        
        if npy_path:
            logging.info(f"Saving embeddings to {npy_path}")
            np.save(npy_path, embeddings)

    return embeddings


def get_row_indices(docs_ids: list, ds_ids: list) -> np.array:
    """
    Get the row indices of the documents in the vectorstore index.

    Arguments:
    ----------
        docs_ids (list): List of document IDs in the vectorstore.
        ds_ids (list): List of document IDs to find in the vectorstore.

    Returns:
    --------
        np.array: Array of row indices corresponding to the ds_ids in the vectorstore.
    """

    return np.array([docs_ids.index(id) for id in ds_ids])

    # return np.array([docs_ids.index(id) for id in ds['doc_id']])


def compute_top_k_retrievals(embeddings1: np.array, 
                         embeddings2: np.array, 
                         top_k: int = 10) -> np.array:
    """
    Perform semantic search to retrieve top-k similar items.
    
    Arguments:
    ----------
    embeddings1: np.array (n_queries, embedding_dim)
        Embeddings for the query set.
    embeddings2: np.array (n_corpus, embedding_dim)
        Embeddings for the corpus set.
    top_k: int
        Number of top similar items to retrieve.

    Returns:
    --------
    np.array: (n_queries, top_k)
        Array containing indices of the top-k retrievals for each query.
    """


    retrievals = []

    logging.info(f"Performing semantic search for top-{top_k} retrievals...")
    logging.info(f"Embeddings1 shape: {embeddings1.shape}, Embeddings2 shape: {embeddings2.shape}")
    search = semantic_search(embeddings1, embeddings2, top_k=top_k)
    logging.info(f"Semantic search completed, processing {len(search)} queries...")
    
    for r in search:
        retrievals.append([chunk['corpus_id'] for chunk in r])    

    return np.array(retrievals)


def compute_retrieval_positions(top_k: np.array, row_indices: np.array, max_K: int) -> np.array:
    """
    Compute the positions of the correct items in the retrievals.

    Arguments:
    ----------
    top_k: np.array (n_queries, top_k)
        Array containing indices of the top-k retrievals for each query.
    row_indices: np.array (n_queries,)
        Array containing the correct indices for each query.
    max_K: int
        Maximum K value for recall@K computation.

    Returns:
    --------
    np.array: (n_queries,)
        Array containing the positions of the correct items in the retrievals.
        If position is not found in top_k, it is set to max_K.
    """

    return np.array([np.where(top_k[i] == idx)[0][0] if idx in top_k[i] else max_K for i, idx in enumerate(row_indices)], dtype=np.int32)


def compute_recall_at_k(positions: np.array, Ks: list) -> dict:
    """
    Compute recall@K scores for a set of positions.

    Arguments:
    ----------
    positions: np.array (n_queries,)
        Array containing the positions of the correct items in the retrievals.
    Ks: list
        List of K values for which to compute recall@K.
    
    Returns:
    --------
    dict: A dictionary containing recall@K scores and the original positions.
    """

    results = {"recall@K": {}, "max_K": max(Ks), "positions": positions.tolist()}

    for K in Ks:
        hits = (positions < K).sum()
        results["recall@K"][K] = float(hits / len(positions))

        logging.info(f"Hits at K={K}: {hits} out of {len(positions)} ({hits/len(positions)*100:.2f}%)")

    return results

