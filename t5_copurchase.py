"""Training-only item-to-user histories for ED2-T5."""

from dataset_utils import HistoryWindows, load_table


def copurchase_windows(sequences, max_history, reverse_path):
    """Predict another distinct purchaser from an item and a prefix of its users."""
    eligible = {}
    for user, items in sequences.items():
        for item in items[:-2]:
            eligible.setdefault(item, {})[user] = None

    # The reverse file supplies order only. Its entries may include held-out events.
    reverse = load_table(reverse_path) if reverse_path.is_file() else {}
    buyers = {}
    for item, users in eligible.items():
        ordered = dict.fromkeys(u for u in map(str, reverse.get(item, ())) if u in users)
        ordered.update(users)  # Append unlisted purchasers in forward-file order.
        buyers[item] = list(ordered)
    return HistoryWindows(buyers, max_history, holdout=0)
