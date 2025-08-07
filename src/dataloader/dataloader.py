import json
import csv
import logging
from abc import ABC, abstractmethod
from langchain_community.vectorstores import FAISS

log = logging.getLogger(__name__)


class DataLoader(ABC):
    """Abstract base class for all data loaders."""

    def __init__(self, data_source: str):
        self.data_source = data_source
        self._data = self.load_data()
        self._keys = list(self._data.keys())
        self._index = 0
        self._total_docs = len(self._keys)

        self.cfg = {
            "data_source": data_source,
        }

    @abstractmethod
    def load_data(self):
        """Load data from the given source."""
        pass

    def __iter__(self):
        self._index = 0
        return self

    def __next__(self):
        if self._index >= len(self._keys):
            raise StopIteration
        key = self._keys[self._index]
        self._index += 1
        return key, self._data[key]

    def __len__(self):
        return self._total_docs

    @property
    def data(self):
        return self._data
    
    @property
    def keys(self):
        return self._keys
    
    @property
    def index(self):
        return self._index
    
    @property
    def total_docs(self):
        return self._total_docs


class VectorstoreLoader(DataLoader):

    # Override the load_data method to load the FAISS vectorstore
    def load_data(self):
        log.info(f"Loading FAISS vectorstore from {self.data_source}")
        vdb = FAISS.load_local(
            self.data_source,
            embeddings=None,
            allow_dangerous_deserialization=True
        )
        docs = vdb.docstore._dict
        log.info(f"Loaded {len(docs)} documents from vectorstore.")
        return docs


class JSONLoader(DataLoader):
    """TODO: Implement JSON loader, handle single JSON file or multiple JSON files in a directory."""
    def load_data(self):
        log.info(f"Loading JSON file from {self.data_source}")
        with open(self.data_source, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return {str(i): doc for i, doc in enumerate(data)}


class CSVLoader(DataLoader):
    """TODO: Implement CSV loader, handle single CSV file or multiple CSV files in a directory."""
    def load_data(self):
        log.info(f"Loading CSV file from {self.data_source}")
        with open(self.data_source, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            data = list(reader)
        return {str(i): row for i, row in enumerate(data)}


class TextFileLoader(DataLoader):
    """TODO: Implement text file loader, 1 single text file or multiple text files in a directory."""

    def load_data(self):
        log.info(f"Loading text file from {self.data_source}")
        with open(self.data_source, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return {str(i): line.strip() for i, line in enumerate(lines) if line.strip()}
