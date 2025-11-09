
"""
Module for plotting analysis results of LLM jury evaluations.
Includes functions for visualizing binary counts, jury votes,
pairwise agreement heatmaps, and more.

Authors: nurasaki
Date: 2025-10

Imports:
from llm_jury.analysis.plots import (
    plot_binary_counts,
    plot_jury_votes,
    plot_pairwise_heatmap,
    report_pairwise_agreement,
)
"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from termcolor import cprint


# 1. Plot binary counts
def plot_binary_counts(df_binary: pd.DataFrame,
                       title: str = 'Proportion of True/False by Model',
                       order: list = None,
                       labels: list = None,
                       hue_order: list = None, 
                       ax: plt.Axes = None) -> tuple[plt.Figure, plt.Axes]:


    """Plots the binary counts of safe/unsafe predictions by model.
    
    Args:
        df_binary (pd.DataFrame): DataFrame containing binary results with columns 'model', 'binary', 'count_rel'.

            Extended df_binary should have the following structure:
            |    | model       | binary   |   count |   count_rel |  
            |---:|:------------|:---------|--------:|------------:|  
            |  0 | DeepSeek-V3 | safe     |     337 | 0.318225    |  
            |  1 | DeepSeek-V3 | unknown  |       1 | 0.000944287 |  
            |  2 | DeepSeek-V3 | unsafe   |     721 | 0.680831    |  
            |  3 | GPT-OSS-20B | safe     |     615 | 0.580737    |  
            |  4 | GPT-OSS-20B | unknown  |      21 | 0.01983     |  

        title (str): Title of the plot.
        order (list): Order of models to display on the x-axis.
        labels (list): Labels for the x-axis ticks.
        hue_order (list): Order of binary categories for the hue.
        ax (plt.Axes): Axes to plot on. If None, a new figure and axes are created.

    Returns:
        tuple(plt.Figure, plt.Axes): The figure and axes with the binary counts plot.
    
    
    """

    # ================================================================================================
    # Plotting binary results
    # ================================================================================================
    if ax is None:
        fig, ax = plt.subplots(figsize=(10,6))
    else:
        fig = ax.get_figure()


    # sns.barplot(df_binary, x="model", y="count_rel", hue="binary", ax=ax, order=llm_labels + ['Jury'], hue_order=hue_order)
    sns.barplot(df_binary, x="model", y="count_rel", hue="binary", ax=ax, order=order, hue_order=hue_order)

    # Set percentage y-ticks
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel('Proportion')
    ax.set_title(title)
    ax.set_xlabel('')

    # Set xtick labels rotation
    if labels is not None:
        ax.set_xticklabels(labels)

    fig.tight_layout()
    return fig, ax


# 2. Plot classes distribution
# >>> TBD
def __TBD____plot_counts(df, column, 
                title=None, 
                xlabel=None, 
                ylabel='Count', 
                # order=order, 
                # labels=labels,
                order=[],
                labels=[],
                multilabel=False,
                colors = None,
                ax=None, normalize=False):
    
    if multilabel:
        vals = pd.Series([v for vals in df[column] for v in vals]).value_counts(normalize=normalize).reset_index()
    else:
        vals = df[column].value_counts(normalize=normalize).to_frame().reset_index()
    # print(vals)

    vals.columns = [column, 'count']

    if ax is None:
        fig, ax = plt.subplots(figsize=(10,6))

    if colors is None:
        colors = sns.color_palette(n_colors=len(order))

    sns.barplot(data=vals, x=column, y='count', hue=column, order=order, hue_order=order, ax=ax, palette=colors,)

    # assing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.

    # Set titles and labels
    ax.set_title(title) if title else None
    ax.set_xlabel(xlabel) if xlabel else None
    ax.set_ylabel(ylabel) if ylabel else None

    # Customize x-ticks
    ax.set_xticks(range(len(labels)))            # ensure correct positions
    ax.set_xticklabels(labels,)                 # set your custom names

    if normalize:
        ax.set_ylabel('Proportion')
        
        # Set percentage y-ticks
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))



# 3. Plot veredict / counting votes
def plot_jury_votes(df_jury: pd.DataFrame, 
                    num_votes_col: str = "majority_num_votes",
                    normalize: bool = True,
                    ax: plt.Axes = None) -> tuple[plt.Figure, plt.Axes]:
    """Plots the distribution of votes counted by the jury.
    
    Args:
        df_jury (pd.DataFrame): DataFrame containing the jury votes in the 'votes' column.
        ax (plt.Axes): Axes to plot on. If None, a new figure and axes are created.

    Returns:
        tuple(plt.Figure, plt.Axes): The figure and axes with the jury votes plot.
    """

    fig, axs = plt.subplots(1, 2, figsize=(14,5), sharey=True)

    df_ = df_jury[num_votes_col].value_counts().to_frame().reset_index()
    df_.columns = ['num_votes', 'count']

    ax = axs[0]
    sns.barplot(data=df_jury[num_votes_col].value_counts(normalize=normalize), ax=ax)
    ax.set_title('Number of votes for the majority label')
    ax.set_xlabel('Number of votes')
    ax.set_ylabel('')

    # Set percentage y-ticks
    if normalize:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))

    ax = axs[1]
    sns.barplot(data=df_jury['majority_votes_group'].value_counts(normalize=normalize), ax=ax,)
    # sns.barplot(data=df_jury['majority_votes_group'].value_counts(normalize=False), ax=ax, order=labels)
    ax.set_title('Majority votes proportion groups')
    ax.set_xlabel('Majority votes proportion group')
    ax.set_ylabel('')
    # ax.set_ylabel('Count')

    # Set percentage x-ticks
    # if normalize:
    #     ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    # ax.set_title('Level of agreement among Jury')

    fig.tight_layout()
    
    
    return fig, ax


# 4. Plot Pairwise Agreement Heatmap
heatmap_args = dict(annot=True, fmt=".0%", cmap="coolwarm", vmin=0, vmax=1, square=True, linewidths=5, cbar_kws={"shrink": 0.8})
def plot_pairwise_heatmap(matrix: pd.DataFrame | np.ndarray,
                          labels: list = [],
                          title: str = "",
                          ax: plt.Axes | None = None,
                          upper_mask_k: int | None = None,
                          **kwargs) -> plt.Axes:
    """Plots a heatmap of pairwise agreement matrix.
    
    Args:
        matrix (pd.DataFrame or np.ndarray): The pairwise agreement matrix.
        labels (list): List of labels for the axes.
        title (str): Title of the heatmap.
        ax (matplotlib.axes.Axes): Axes to plot on. If None, a new figure and axes are created.
        upper_mask_k (int or None): If int, masks the upper triangle of the matrix starting from the k-th diagonal.
            - k=0 masks the main diagonal and above
            - k=1 masks above the main diagonal
            - If None, no masking is applied.
        **kwargs: Additional arguments to pass to the heatmap function.

    Returns:
        matplotlib.axes.Axes: The axes with the heatmap.
    """
    
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    matrix = matrix.values if not isinstance(matrix, np.ndarray) else matrix
    ylabels = labels
    xlabels = labels

    if upper_mask_k is not None:
        k = upper_mask_k if type(upper_mask_k) == int else 0
        mask = np.triu(np.ones_like(matrix, dtype=bool), k=k)

        if upper_mask_k == 0:
            matrix = matrix[1:, :-1]
            mask = mask[1:, :-1]
            ylabels = labels[1:]
            xlabels = labels[:-1]
    
    else:
        mask = None
    

    sns.heatmap(matrix, mask=mask, xticklabels=xlabels, yticklabels=ylabels, ax=ax, **{**heatmap_args, **kwargs})

    ax.set_title(title)
    ax.set_xticklabels(xlabels,)
    ax.set_yticklabels(ylabels, rotation=0)

    return ax


# 5. Plot Agreement with Jury   
def report_pairwise_agreement(df_pw, pw_labels, jury_col='Jury', heatmap_args={}):

    cprint("Pairwise agreement computation...", "yellow")
    cprint(f"LLM labels: {pw_labels}")
    cprint(f"Data shape: {df_pw.shape}")

    # ====================================================================================
    # Pairwise Agreement
    # ====================================================================================

    df_pw_agreement = pairwise_agreement(df_pw, pw_labels,)
    display(df_pw_agreement.round(3))
    display((df_pw_agreement*df_pw.shape[0]).round(0).astype(int))

    # labels = llm_labels + ['Jury']
        
    # **{**heatmap_args, **kwargs}
    heatmap_defaults = {
        "title": "Pairwise Agreement between LLMs and Jury",
        "labels": pw_labels,
        "upper_mask_k": 0,
    }

    ax = plot_pairwise_heatmap(df_pw_agreement, **{**heatmap_defaults, **heatmap_args})


    # ====================================================================================
    # Agreement with Jury
    # ====================================================================================
    fig, ax = plt.subplots(figsize=(10,6))
    sns.barplot(data=df_pw_agreement[jury_col][:-1], ax=ax,)
    ax.set_title('Agreement with Jury')
    ax.set_ylabel('Agreement Rate')

    # Percentage y-ticks
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))


from sklearn.metrics import confusion_matrix
def plot_confusion_matrix(y_true, y_pred, 
                          known_categories,
                          known_categories_abbrv,
                          true_label,
                          predicted_label,
                          title):

    """Plot a classification report (multi-class)
    
    >>> Plot 1: Confusion matrix (shape n_clases x n_classes)
    >>> Plot 2: Support counts (true vs predicted)
    >>> Plot 3: Metrics (precision, recall, f1-score)
    """

    cm = confusion_matrix(y_true, y_pred, labels=known_categories)
    fig, axs = plt.subplots(
        ncols=3, figsize=(14, 6),
        gridspec_kw={'width_ratios': [2, 1, 1]},   # 50%, 25%, 25%
        constrained_layout=True                    # or use fig.tight_layout() later
    )


    ax = axs[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                square=True, cbar=False,
                # vmin=0, vmax=100,
                xticklabels=known_categories_abbrv,
                yticklabels=known_categories_abbrv)

    ax.set_xlabel(f"{predicted_label} (\"Predicted\")")


    # xaxis/label top
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')


    # ax.set_title(f"{category}")
    ax.set_ylabel(f"{true_label} (\"True\")")
    
    # Space between plot and title
    ax.set_title(title, pad=40)


    # =================================================================================
    # Support counts
    # =================================================================================
    
    true_values = cm.sum(axis=1)
    predicted_labels = cm.sum(axis=0)

    ax = axs[1]
    cm_counts = np.array([true_values, predicted_labels]).T
    # cm_counts = np.array([predicted_labels, predicted_labels/predicted_labels.sum(), true_values, true_values/true_values.sum()]).T

    annot = [
        [f"{v:.0f}\n({(v/true_values.sum()):.0%})"  for v in true_values],
        [f"{p:.0f}\n({(p/predicted_labels.sum()):.0%})" for p in predicted_labels]
    ]
    
    annot = np.array(annot).T
    sns.heatmap(cm_counts, annot=annot, fmt="", cmap='Blues', ax=ax, 
                square=True, cbar=False,
                xticklabels=['Label (true)', 'Jury (pred)'],
                yticklabels=known_categories_abbrv)


    ax.set_title("Support Counts", pad=40)

    # xaxis/label top
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')


    # =================================================================================
    # Metrics
    # =================================================================================

    recall = cm.diagonal() / cm.sum(axis=1)
    precision = cm.diagonal() / cm.sum(axis=0)
    f1_score = 2 * (precision * recall) / (precision + recall)

    cm_scores = np.array([precision, recall, f1_score]).T

    ax = axs[2]
    sns.heatmap(cm_scores, annot=True, fmt='.0%', 
                cmap='Blues', 
                ax=ax, 
                square=True, cbar=False,
                xticklabels=['Precision', 'Recall', 'F1-Score'],
                yticklabels=known_categories_abbrv)

    ax.set_title("Classification Metrics", pad=40)

    # xaxis/label top
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    
    return cm
    # fig.tight_layout()









def __TBD__plot_confusion_matrix(y_true, y_pred, normalize=None, labels=None, true_label="True Label", pred_label="Predicted Label", ax=None,  **kwargs):

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    

    if normalize == "true":
        kwargs.setdefault("fmt", ".0%")

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    
    # --------------------------------------------------------------------------------
    # print(cm)
    # y_true_counts = np.unique(y_true.astype(int), return_counts=True)
    # y_pred_counts = np.unique(y_pred.astype(int), return_counts=True)
    # print(f"y_true counts {true_label}: {y_true_counts}")
    # print(f"y_pred counts {pred_label}: {y_pred_counts}")
    # --------------------------------------------------------------------------------

    sns.heatmap(cm, ax=ax, **{**cm_plot_args, **kwargs})
    
    ax.set_ylabel(true_label)
    ax.set_xlabel(pred_label)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels, rotation=0)

    return ax



def plot_classification_metrics(report: dict, 
                                known_categories: list,
                                known_categories_abbrv: list = None,
                                class_col: str = 'class',
                                metrics: list = ['precision', 'recall', 'f1-score', 'support'],
                                n_values: int = None,
                                title = 'Classification Report Metrics by Class',
                                ax: plt.Axes = None) -> plt.Axes:
    """Plot classification metrics (precision, recall, f1-score) for each class.
    """
    

    palette = sns.color_palette("Blues", n_colors=10)[-6:-3] + sns.color_palette("Greens", n_colors=4)[-3:-2]
    df_report = pd.DataFrame(report).T.reset_index(names='class')
    df_report = df_report[df_report['class'].isin(known_categories)]
    
    
    # Normalize support to proportions
    if 'support' in metrics:    
        if n_values is None:
            n_values = df_report['support'].sum()

        df_report['support'] = df_report['support']/n_values


    df_metrics = df_report[[class_col] + metrics].melt(id_vars=class_col, value_vars=metrics, var_name="metric", value_name="value")
    # =====================================================================================



    if ax is None:
        fig, ax = plt.subplots(figsize=(10,6))

    sns.barplot(df_metrics, x='class', y='value', hue='metric', order=known_categories, ax=ax, palette=palette)



    # Add annotations to "support" bars
    # ------------------------------------------------------------------------------------
    for patch, row in zip(ax.patches, df_metrics.itertuples()):
        
        if row.metric == "support":  # only annotate the support bars
            x = patch.get_x() + patch.get_width() / 2
            y = patch.get_height()
            ax.text(
                x, y + 0.01,                            # slightly above the bar
                f"{int(row.value*n_values)}",           # plot absolute count
                ha="center", va="bottom",
                fontsize=8, color="black"
            )
    # ------------------------------------------------------------------------------------




    # Fix the warning: first set ticks, then labels
    # ax.set_xticklabels(known_categories_abbrv) => warning
    ax.set_xticks(range(len(known_categories)))
    ax.set_xticklabels(known_categories_abbrv)

    ax.axhline(report['accuracy'], color='red', linestyle='--', label=f'Accuracy {report["accuracy"]:.2f}', linewidth=0.7)
    ax.legend()

    # Percentage y-ticks
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel('')
    ax.set_title(title)

    return ax




def __TBD__plot_classification_report(df_jury: pd.DataFrame, 
                               llm: str, 
                               order: list) -> plt.Axes:
    """Plot the classification report for a specific LLM.
    
    Args:
        df_jury (pd.DataFrame): DataFrame containing the jury and LLM predictions.
        llm (str): The column name of the LLM to evaluate.
        order (list): The order of classes for plotting.
    
    
    Returns:
        plt.Axes: The axes with the classification report plot.
    """


    cprint(f"Classification report for {llm}:", "cyan")
    y_true = df_jury[llm].apply(lambda x: ','.join(x) if isinstance(x, list) else x)
    y_pred = df_jury['majority_vote']

    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    print(classification_report(y_true, y_pred, zero_division=0))
    # y_true = df_jury[accused_col].apply(lambda x: ','.join(x) if isinstance(x, list) else x)
    # y_pred = df_jury['majority_vote']
    # report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    print(report['accuracy'])
    df_report = pd.DataFrame(report).T.reset_index(names='class')[:9]
    cols = ['class', 'precision', 'recall', 'f1-score']


    fig, ax = plt.subplots(figsize=(10,6))

    df_metrics = df_report[cols].melt(id_vars="class", value_vars=cols[1:], var_name="metric", value_name="value")
    sns.barplot(df_metrics, x='class', y='value', hue='metric', order=order[:9])

    ax.axhline(report['accuracy'], color='red', linestyle='--', label=f'Accuracy {report["accuracy"]:.2f}')
    ax.legend()

    # Percentage y-ticks
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.set_ylabel('')
    ax.set_title('Classification Report Metrics by Class')

    return ax

