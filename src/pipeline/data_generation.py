import logging
log = logging.getLogger(__name__)

import os
import json
from datetime import datetime

from omegaconf import OmegaConf
from termcolor import cprint
from src.utils.files import load_json_file, save_json_file


from src.llms.llms import LLM
from src.dataloader.dataloader import DataLoader


class DataGenerationPipeline:

    """
    Pipeline class for managing the processing of documents using a language model (LLM).
    
    This class handles the following responsibilities:
    - Initializes with configuration, LLM, and dataloader.
    - Loads previously processed responses from a save path if available.
    - Iterates through documents from the dataloader, generating responses with the LLM.
    - Skips documents that have already been processed.
    - Appends new responses to an internal JSON structure and saves incrementally.
    - Maintains a list of processed document IDs to avoid duplication.
    
    Attributes:
        cfg: Configuration object containing processing and save path settings.
        llm: Language model instance used for generating responses.
        model_id: Identifier for the LLM model.
        dataloader: Iterable providing (doc_id, doc) pairs for processing.
        save_path: Path to save/load processed responses.
        processed_ids: List of document IDs that have already been processed.
        json_responses: Dictionary storing configuration, model ID, and all responses.
    
    Methods:
        process_data():
            Processes documents from the dataloader, generates responses using the LLM,
            saves results incrementally, and logs progress.
    """

    def __init__(self, llm: LLM, dataloader: DataLoader, save_path: str):

        cprint("Initializing Data Generation Pipeline...", "yellow")

        # Initialize configuration, LLM, and dataloader
        self.llm = llm
        self.dataloader = dataloader

        # Initialize save path and processed IDs
        self.save_path = save_path
        self.cfg = {
            "__class__": self.__class__.__module__ + "." + self.__class__.__name__,
            "save_path": self.save_path,
            "dataloader": self.dataloader.cfg,
            "llm": self.llm.cfg,
        },


        # Load previously processed responses if save path exists
        if self.save_path and os.path.exists(self.save_path):
            log.info(f"Loading previously processed responses from: {self.save_path}")
            self.json_responses = load_json_file(self.save_path)
            self.processed_ids = [resp['doc_id'] for resp in self.json_responses.get("responses", [])]
            self.json_responses["config"] = self.cfg
            log.info(f"Loaded {len(self.json_responses['responses'])} previously processed responses.")
        
        else:
            log.info(f"Save path does not exist or is not set: {self.save_path}")
            self.processed_ids = []
            self.json_responses = {
                "config": self.cfg,
                "responses": [],
            }

        # cprint(self.json_responses, "red")
    

    def process_data(self):
        log.info("Starting data processing...")

        # New document counter
        num_new = 0

        # Iterate dataloader and process each document
        for doc_id, doc in self.dataloader:
            
            # Skip if document has already been processed
            if doc_id in self.processed_ids:
                log.debug(f"Document {doc_id} already processed, skipping.")
                continue

            # Get document content and generate response using the LLM
            content = getattr(doc, "page_content", doc)  # support both FAISS and raw dict/text
            try:
                response = self.llm.generate(content)
            except Exception as e:
                log.warning(f"Error processing doc {doc_id}: {e}")
                continue

            # Append response to json_responses and processed_ids
            self.processed_ids.append(doc_id)
            self.json_responses['responses'].append({
                "doc_id": doc_id,
                "timestamp": datetime.now().isoformat(),
                "response": response,
            })

            # Log progress
            num_new += 1
            log.info(f"Processed doc {num_new}/{self.dataloader.total_docs - len(self.processed_ids)} (total {self.dataloader.total_docs}) ; doc_id: {doc_id} (time: {response['response_time']:.2f}s)")

            # Print response for debugging
            cprint(json.dumps(response, indent=2), "green")

            # Save incrementally
            save_json_file(self.json_responses, self.save_path)
            # log.info(f"Saved {len(self.json_responses['responses'])} responses to {self.save_path}")

        # Final save
        save_json_file(self.json_responses, self.save_path)
        log.info(f"Processing complete. Total new responses: {num_new}. Total saved: {len(self.json_responses['responses'])}")
