import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def build_repost_network(
    repost_df: pd.DataFrame,
    repost_author_col: str = "user_id",
    post_author_col: str = "retweeted_user_id",
    cred_rating_col: str = "credibility_score",
    low_cred_thr: float = None,
    no_self_loops: bool = True,
    return_dataframe: bool = True,
):
    """
    Build an edge list from retweets samples.
    """

    edges = {}

    if low_cred_thr is not None:
        repost_df = repost_df[repost_df[cred_rating_col] <= low_cred_thr]

    for repost in repost_df[[post_author_col, repost_author_col]].itertuples():

        source_id, target_id = repost[1], repost[2]

        if no_self_loops and source_id == target_id:
            continue

        edge_id = (source_id, target_id)

        try:
            edges[edge_id] += 1
        except KeyError:
            edges[edge_id] = 1

    if return_dataframe:
        edges = pd.DataFrame(
            [(source, target, weight) for (source, target), weight in edges.items()],
            columns=["source", "target", "weight"],
        )

    return edges


def add_unranked_user(
    reshares_df: pd.DataFrame,
    ranking: list,
    author_col: str = "user_id",
    target_col: str = "retweeted_user_id",
    min_score: float = 0,
) -> None:
    """
    This function add missing nodes to a rank, setting them to the minimal score value.
    This is done to grant that all the nodes from a training set get a score in any ranking.
    Since if a node does not appear in a ranking this mean that such node has the minimum score,
    it is added at the very end of the ranking with minimal allowed score.
    NOTE: All added node will get the same score value. That's mean introducing ties in the ranking.
    All those ties will be at the end of the ranking.
    """

    items = pd.concat([reshares_df[author_col], reshares_df[target_col]]).unique()
    ranked_items = set([xid for (xid, _) in ranking])

    for i in items:
        if i not in ranked_items:
            entry = (i, min_score)
            ranking.append(entry)


def node_strenght_ranker(
    train_data: pd.DataFrame,
    repost_author_col: str = "user_id",
    post_author_col: str = "retweeted_user_id",
    cred_rating_col: str = "credibility_score",
    cred_thr: float = 39.0,
    no_self_loops=True,
    outgoing_only=False,
) -> list:

    edgelist_df = build_repost_network(
        train_data,
        repost_author_col=repost_author_col,
        post_author_col=post_author_col,
        cred_rating_col=cred_rating_col,
        low_cred_thr=cred_thr,
        no_self_loops=no_self_loops,
    )

    # Evaluate only outgoing links for ranking
    ranking = edgelist_df.groupby("source")[["weight"]].sum()

    if not outgoing_only:
        ranking = [ranking, edgelist_df.groupby("target")[["weight"]].sum()]

        ranking = pd.concat(ranking)
        #     [
        #         edgelist_df.groupby("source")[["weight"]].sum(),
        #         edgelist_df.groupby("target")[["weight"]].sum(),
        #     ]
        # )

        ranking = ranking.reset_index().groupby("index")[["weight"]].sum()

    ranking = ranking.sort_values(by="weight", ascending=False)

    ranking = list(ranking.to_dict()["weight"].items())

    add_unranked_user(
        train_data,
        ranking,
        author_col=post_author_col,
        target_col=post_author_col
    )

    return ranking


def network_dismantle(network_df: pd.DataFrame, ranking: list, at_k: int = None):
    """
    Network dismantling procedure.

    Arguments:
        network_df (pandas.DataFrame): The network DataFrame as edgelist (source, target, weight)
        ranking (dict): A ranking with the format k: v where k is the item ID and v is the score
        at_k (int): Dismantle up to at_k rank position (excluded), rank start at 1
    Returns:
        list: A list of pairs (k, v) where k is the removed node name and v is
        the remaining misinformation fraction. First value is (FULL, 1.0) by default.
    """

    # The total misinformation retweeted
    total_misinformation = network_df["weight"].sum()

    # Hold the network to be dismantled
    dismantled_network_df = network_df.copy()

    # Track the remaining misinformation
    misinformation_track = [("FULL", 1.0)]

    for i, (author, _) in enumerate(ranking, start=1):

        # Cutoff condition
        if at_k is not None and i == at_k + 1:
            break

        # Removing a non present node would result in repeating the previous value...
        if (
            not dismantled_network_df.source.isin([author]).any()
            and dismantled_network_df.target.isin([author]).any()
        ):
            continue  # ...skip the appending since actually we're not removing

        # Build a boolean mask for edges
        remaining_edges_mask = (dismantled_network_df.source != author) & (
            dismantled_network_df.target != author
        )

        # Remove all edges involving the current author (node)
        dismantled_network_df = dismantled_network_df[remaining_edges_mask]

        # The ratio of current remaining misinformation in the network
        remaining_misinformation = (
            dismantled_network_df.weight.sum() / total_misinformation
        )

        # Append data to the track list
        misinformation_track.append((author, remaining_misinformation))

    return misinformation_track


def log_scale_sequence(n):
    """
    Generate a sequence of indices with logarithmic spacing.

    Args:
        n (int): Maximum index value

    Returns:
        list: Indices with logarithmic distribution
    """
    if n < 1:
        return []

    # More efficient logarithmic sequence generation
    sequence = []
    current_power = 1

    while current_power <= n:
        # Directly generate log-distributed indices
        start = current_power
        end = min(n + 1, current_power * 10)
        sequence.extend(range(start, end, current_power))

        current_power *= 10

    return sequence


def plot_dismantling(
    df,
    colors=None,
    markers=None,
    markersize=6,
    linewidth=1.5,
    x_label="Rank (log scale)",
    y_label="Misinformation fraction",
    plot_title="Misinformation re-post network: dismantling",
    legend_title="Ranking method",
    title_fontsize=14,
    labels_fontsize=12,
    legend_fontsize=12,
):

    dflen = len(df)

    colors = colors or plt.cm.tab10.colors
    markers = markers or ["o"] * len(df.columns)

    x = np.arange(dflen)
    log_positions = log_scale_sequence(dflen - 1)

    plt.figure(figsize=(12, 6))

    for i, col in enumerate(df.columns):

        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        # Plot line with markers
        plt.plot(
            x,
            df[col],
            label=col,
            color=color,
            linestyle="-",
            linewidth=linewidth,
            marker=marker,
            markevery=log_positions,
            markersize=markersize,
        )

    plt.xscale("symlog")
    plt.xlim(0, dflen - 1)  # Explicitly set x-axis limits
    plt.xlabel(x_label, fontsize=labels_fontsize)
    plt.ylabel(y_label, fontsize=labels_fontsize)
    plt.legend(
        title=legend_title, fontsize=legend_fontsize, title_fontsize=labels_fontsize
    )
    plt.title(plot_title, fontsize=title_fontsize)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    plt.tight_layout()
    plt.axhline(y=0.5, color="silver", linestyle="--", alpha=0.7)
    plt.show()