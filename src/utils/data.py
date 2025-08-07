

def preprocess_document(document: str) -> str:
    """Remove the first paragraph from a document."""
    split_token = "\n\n"
    pos = document.find(split_token)
    return document[pos + len(split_token):] if pos != -1 else document
