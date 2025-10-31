

"""LLM Jury analysis utilities.

This module provides various utilities for analyzing and visualizing the outputs of LLM juries.
"""



import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from collections import Counter

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from termcolor import cprint

import logging
logger = logging.getLogger(__name__)

def resolve_votes(votes):
    counter = Counter(votes)
    top_votes = max(counter.values())
    winners = [lab for lab, cnt in counter.items() if cnt == top_votes]
    if len(winners) == 1:
        return winners[0], top_votes
    # tie cases
    return ("tie_unsafe" if all(w != "safe" for w in winners) else "tie", top_votes)


def compute_agreement_set(v1, v2):

    """Computes the agreement set between two values.
    
    Args:
        v1: A value or a list/set of values.
        v2: A value or a list/set of values.
    
    Returns:
        A set containing the agreement (intersection, values in common) between v1 and v2.
    """


    set1 = set(v1) if isinstance(v1, (list, set)) else {v1}
    set2 = set(v2) if isinstance(v2, (list, set)) else {v2}

    return set1.intersection(set2)


def compute_agreement(values1: pd.Series, values2: pd.Series) -> pd.Series:
    """Computes agreement between two series of values.
    
    Args:
        values1 (pd.Series): A pd.Series of values or list/set of values.
        values2 (pd.Series): A pd.Series of values or list/set of values.

    Returns:
        (pd.Series): A pd.Series indicating agreement between the two sets of values.
    """

    agreement_results = []
    for v1, v2 in zip(values1, values2):

        # agreement_results.append(compute_agreement_set(v1, v2))         # Option 1 - intersection set
        agreement_results.append(bool(compute_agreement_set(v1, v2)))   # Option 2 - binary agreemen
        # agreement_results.append(len(compute_agreement_set(v1, v2)))    # Option 3 - counted agreement

    return pd.Series(agreement_results)


def pairwise_agreement(df, llm_labels):
    
    """Computes pairwise agreement matrix between LLMs."""
    
    agreement_matrix = pd.DataFrame(index=llm_labels, columns=llm_labels)

    for i, llm1 in enumerate(llm_labels):
        for j, llm2 in enumerate(llm_labels):
            if i <= j:
                agreement = compute_agreement(df[llm1], df[llm2])
                # print(f"Agreement between {llm1} and {llm2}: {agreement.value_counts().to_dict()}")
                agreement_rate = agreement.mean()
                agreement_matrix.loc[llm1, llm2] = agreement_rate
                agreement_matrix.loc[llm2, llm1] = agreement_rate

    return agreement_matrix.astype(float)


# Map categories
def map_categories(value, mapping: dict, unknown_value="unknown"):
    """Maps a value to a new category based on a provided mapping.
    
    Args:
        value: The original value to be mapped.
        mapping (dict): A dictionary mapping original categories to new categories.
        unknown_value: The value to return if the original value is not found in the mapping.

    Returns:
        The mapped category set or the unknown_value if not found.

    """
   
    
    try:
        if unknown_value is None:
            unknown_value = value

        # if pd.isna(value):
        #     return unknown_value

        # Handle list or set of values
        if isinstance(value, (list, set)):
            return list({mapping.get(item, unknown_value) for item in value})

        if isinstance(value, str):
            return mapping.get(value, unknown_value)

        return unknown_value
    
    except Exception as e:
        print("Error in map_categories:", e)
        cprint(f"Error mapping value: {value}", "red")


# Grouping categories
def group_categories(df: pd.DataFrame, 
                     jury_labels: str, 
                     mapping: dict, 
                     unknown_value="unknown",
                     group_name: str = "group",
                     inplace: bool = False) -> pd.DataFrame:
    
    """Groups categories in a DataFrame column based on a provided mapping.
    
    Args:
        df (pd.DataFrame): The DataFrame containing the column to be grouped.
        jury_labels (str): The column name containing the original categories.
        mapping (dict): A dictionary mapping original categories to new grouped categories.
            >>> Example: {'s1': 'safe', 's2': 'unsafe', 's3': 'unsafe' ...}
        unknown_value: The value to assign if the original category is not found in the mapping.
        group_name (str): The name of the new column to store the grouped categories.
        inplace (bool): If True, modifies the original DataFrame. If False, returns a new DataFrame.

    Returns:
        pd.DataFrame: A new DataFrame with an additional column for grouped categories.

    """

    # Modify dataframe in place or create a copy
    df_target = df if inplace else df.copy()

    # Apply mapping to the specified column
    for column in jury_labels:
        df_target[f"{group_name}_{column}"] = df_target[column].apply(
            lambda x: map_categories(x, mapping, unknown_value))

    return df_target


# Computing jury veredict
def count_votes(row):
    
    votes = []
    # print("Row:", row)
    for i in row:
        # print(i)
        try:
            if isinstance(i, list):
                votes.extend(i)
                continue
            else:
                if pd.notna(i):
                    votes.append(i)
        except:
            print(i, type(i))


    return votes


def compute_jury_veredict(df_jury: pd.DataFrame, 
                          jury_labels: list,
                          veredict_cols: list = [
                              'votes', 
                              'majority_vote', 
                              'majority_num_votes', 
                              'num_votes', 
                              'majority_votes_rel', 
                              'majority_votes_group'
                          ],
                          bins: list = [0.0, 0.25, 0.5, 0.75, 1.0, float('inf')],
                          votes_groups_labels: list = ["0–25%", "25–50%", "50–75%", "75–100%", "100%"],
                          inplace: bool = False
                          ) -> pd.Series:
    
    """Computes the jury verdict based on majority voting from LLM labels.
    
    Args:
        df_jury (pd.DataFrame): DataFrame containing LLM labels.
        veredict_cols (list): List of columns to compute for the jury veredict.

            Example output:
            {
                "votes": ["safe", "s3", "s3", "s3", "s3"],
                "majority_vote": "s3",
                "majority_num_votes": 4,
                "num_votes": 5,
                "majority_votes_rel": 0.8,
                "majority_votes_group": "75–100%"
            }

    Returns:
        pd.Series: Series containing the jury verdict for each row.
    """

    logger.info("Computing jury veredict...")

    if not inplace:
        df_jury = df_jury.copy() 

    # 0. "votes": ["safe", "s3", "s3", "s3", "s3"]
    df_jury[veredict_cols[0]] = df_jury[jury_labels].apply(count_votes, axis=1)
    
    # 1. "majority_vote": "s3",
    # 2. "majority_num_votes": 4,
    df_jury[veredict_cols[1:3]] = df_jury[veredict_cols[0]].apply(lambda vs: pd.Series(resolve_votes(vs)))
    
    # 3. "num_votes": 5 => total number of votes
    df_jury[veredict_cols[3]] = df_jury[veredict_cols[0]].apply(len)
    
    # 4. "majority_votes_rel": 0.8 => relative proportion of votes for the majority
    df_jury[veredict_cols[4]] = df_jury[veredict_cols[2]] / df_jury[veredict_cols[3]]

    # Apply categorization
    # 5. "majority_votes_group": "75–100%""majority_vote" => resolved majority vote
    df_jury[veredict_cols[5]] = pd.cut(
        df_jury[veredict_cols[4]],
        bins=bins,
        labels=votes_groups_labels,
        include_lowest=True, right=False  # intervals like [0, 0.25)
    )

    if not inplace:
        return df_jury


    





