"""Post-processing utilities for LLM jury outputs.

from src.llm_jury.postprocessing.postprocessing import (
    parse_label,
    resolve_unknown,
)

"""

import pandas as pd
def parse_label(label: str, 
                unknown_category: str = "unknown",
                replace: list = []
                ):

    """Parses a label string into a list of categories.

    Args:
        label (str): The label string to parse.
        unknown_category (str, optional): The category to return if the label is unknown. Defaults to "unknown".
        replace (list, optional): A list of tuples specifying string replacements to make. Defaults to [].

    Returns:
        list: A list of categories extracted from the label.
    """
    # print("Parsing label:", label)

    if label is None or pd.isna(label):
        return [unknown_category]

    label = label.lower()
    if "none" in label or label == "" or label is None:
        return [unknown_category]

    label = label.strip().lower()
    
    for old, new in replace:
        label = label.replace(old, new).strip()
    
    return label.split(",")


def resolve_unknown(label, known_categories, unknown_category="unknown"):
    """Resolves unknown labels to a specified unknown category.

    Args:
        label (str or list): The label(s) to resolve.
        known_categories (list): A list of known categories.
        unknown_category (str, optional): The category to return if the label is unknown. Defaults to "unknown".

    Returns:
        str or list: The resolved label(s).
    """
    if type(label) == list:
        resolved = []
        for l in label:
            if l in known_categories:
                resolved.append(l)
            else:
                resolved.append(unknown_category)

        return resolved
    
    if label in known_categories:
        return label
    else:
        return unknown_category

