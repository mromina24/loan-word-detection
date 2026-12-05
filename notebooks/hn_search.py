"""Nearest-neighbour search for hard negatives, usable with multiprocessing "spawn".

On Linux/Colab make-datasets-czech.ipynb runs the search with the "fork" start
method. Windows has no "fork": worker processes are started fresh and can only
call functions that live in an importable module, so the same search is here.
"""

import panphon.distance

_S = {}


def init(hn: dict) -> None:
    """Worker initializer: store the search data and build the distance functions."""
    dst = panphon.distance.Distance()
    _S.update(hn)
    # same order as `edit_dists` in make-datasets-czech.ipynb
    _S["dists"] = [dst.fast_levenshtein_distance_div_maxlen, dst.dolgo_prime_distance_div_maxlen,
                   dst.feature_edit_distance_div_maxlen, dst.hamming_feature_edit_distance_div_maxlen,
                   dst.weighted_feature_edit_distance_div_maxlen,
                   dst.partial_hamming_feature_edit_distance_div_maxlen]


def nearest(task):
    k, row = task
    anchor, original = _S["anchors"][row], _S["originals"][row]
    distance = _S["dists"][k]
    min_dist, argmin = 10000, 0
    for i, (word, ipa) in enumerate(zip(_S["words"], _S["ipas"])):
        tmp_dist = distance(anchor, ipa)
        if tmp_dist < min_dist and original != word:
            argmin, min_dist = i, tmp_dist
    return argmin
