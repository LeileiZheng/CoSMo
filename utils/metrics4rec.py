import math
import numpy as np
import heapq
import pandas as pd


def recall_at_k(r, k, all_pos_num):
    r = np.asarray(r)[:k]
    return np.sum(r) / all_pos_num





def mean_reciprocal_rank(rs):
    """Score is reciprocal of the rank of the first relevant item
    First element is 'rank 1'.  Relevance is binary (nonzero is relevant).
    Example from http://en.wikipedia.org/wiki/Mean_reciprocal_rank
    >>> rs = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
    >>> mean_reciprocal_rank(rs)
    0.61111111111111105
    >>> rs = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    >>> mean_reciprocal_rank(rs)
    0.5
    >>> rs = [[0, 0, 0, 1], [1, 0, 0], [1, 0, 0]]
    >>> mean_reciprocal_rank(rs)
    0.75
    Args:
        rs: Iterator of relevance scores (list or numpy) in rank order
            (first element is the first item)
    Returns:
        Mean reciprocal rank
    """
    rs = (np.asarray(r).nonzero()[0] for r in rs)
    return np.mean([1.0 / (r[0] + 1) if r.size else 0.0 for r in rs])


def r_precision(r):
    """Score is precision after all relevant documents have been retrieved
    Relevance is binary (nonzero is relevant).
    >>> r = [0, 0, 1]
    >>> r_precision(r)
    0.33333333333333331
    >>> r = [0, 1, 0]
    >>> r_precision(r)
    0.5
    >>> r = [1, 0, 0]
    >>> r_precision(r)
    1.0
    Args:
        r: Relevance scores (list or numpy) in rank order
            (first element is the first item)
    Returns:
        R Precision
    """
    r = np.asarray(r) != 0
    z = r.nonzero()[0]
    if not z.size:
        return 0.0
    return np.mean(r[: z[-1] + 1])

def precision_at_k(r, k):
    """Score is precision @ k
    Relevance is binary (nonzero is relevant).
    >>> r = [0, 0, 1]
    >>> precision_at_k(r, 1)
    0.0
    >>> precision_at_k(r, 2)
    0.0
    >>> precision_at_k(r, 3)
    0.33333333333333331
    >>> precision_at_k(r, 4)
    Traceback (most recent call last):
        File "<stdin>", line 1, in ?
    ValueError: Relevance score length < k
    Args:
        r: Relevance scores (list or numpy) in rank order
            (first element is the first item)
    Returns:
        Precision @ k
    Raises:
        ValueError: len(r) must be >= k
    """
    assert k >= 1
    r = np.asarray(r)[:k] != 0
    if r.size != k:
        raise ValueError("Relevance score length < k")
    return np.mean(r)

def average_precision(r):
    """Score is average precision (area under PR curve)
    Relevance is binary (nonzero is relevant).
    >>> r = [1, 1, 0, 1, 0, 1, 0, 0, 0, 1]
    >>> delta_r = 1. / sum(r)
    >>> sum([sum(r[:x + 1]) / (x + 1.) * delta_r for x, y in enumerate(r) if y])
    0.7833333333333333
    >>> average_precision(r)
    0.78333333333333333
    Args:
        r: Relevance scores (list or numpy) in rank order
            (first element is the first item)
    Returns:
        Average precision
    """
    r = np.asarray(r) != 0
    out = [precision_at_k(r, k + 1) for k in range(r.size) if r[k]]
    if not out:
        return 0.0
    return np.mean(out)


def mean_average_precision(rs):
    """Score is mean average precision
    Relevance is binary (nonzero is relevant).
    >>> rs = [[1, 1, 0, 1, 0, 1, 0, 0, 0, 1]]
    >>> mean_average_precision(rs)
    0.78333333333333333
    >>> rs = [[1, 1, 0, 1, 0, 1, 0, 0, 0, 1], [0]]
    >>> mean_average_precision(rs)
    0.39166666666666666
    Args:
        rs: Iterator of relevance scores (list or numpy) in rank order
            (first element is the first item)
    Returns:
        Mean average precision
    """
    return np.mean([average_precision(r) for r in rs])

def dcg_at_k(r):
    r = np.asarray(r)
    return np.sum(r / np.log2(np.arange(2, len(r) + 2)))

def ndcg_at_k(r, k):
    dcg_max = dcg_at_k(sorted(r, reverse=True))
    if not dcg_max:
        return 0.0
    return dcg_at_k(r) / dcg_max

# def average_precision_at_k(rel, k, num_gt):
#     rel = rel[:k]
#     denom = min(num_gt, k)
#     hit = 0
#     ap = 0.0
#     for i, r in enumerate(rel, start=1):  # i=1..len(rel)
#         if r == 1:
#             hit += 1
#             ap += hit / i  # Precision@i
#     return ap / denom

def average_precision_at_k(rel, k, num_gt):
    rel = rel[:k]

    hit = 0
    ap = 0.0
    for i, r in enumerate(rel, start=1):
        if r == 1:
            hit += 1
            ap += hit / i   # Precision@i

    return ap / hit if hit > 0 else 0.0

def evaluate_once(topk_preds, groundtruth, topk):
    gt_set = set(groundtruth)
    rel = []
    for iid in topk_preds:
        if iid in gt_set:
            rel.append(1)
        else:
            rel.append(0)
    return {
        "precision@k": len(set(topk_preds) & gt_set) / topk,# precision_at_k(rel, topk),
        "recall@k": len(set(topk_preds) & gt_set) / len(gt_set), # recall_at_k(rel, topk, len(gt_set)),
        "ndcg@k": ndcg_at_k(rel, topk),
        "hit@k": 1 if np.sum(rel) > 0 else 0,
        "ap@k": average_precision_at_k(rel, topk, num_gt=len(gt_set)),
        "rel": rel,
    }


def evaluate_all(topk_preds, groudtruth, topk=10):
    avg_prec, avg_recall, avg_ndcg, avg_hit = 0.0, 0.0, 0.0, 0.0
    avg_map = 0.0
    rs = []
    cnt = 0
    for uid in range(len(topk_preds)):
        curr_topk_preds = topk_preds[uid][:topk]
        result = evaluate_once(curr_topk_preds, groudtruth[uid], topk)
        avg_prec += result["precision@k"]
        avg_recall += result["recall@k"]
        avg_ndcg += result["ndcg@k"]
        avg_hit += result["hit@k"]
        avg_map += result["ap@k"]
        rs.append(result["rel"])
        cnt += 1

    avg_prec = avg_prec / cnt
    avg_recall = avg_recall / cnt
    avg_ndcg = avg_ndcg / cnt
    avg_hit = avg_hit / cnt
    avg_map = avg_map / cnt
    msg = "\nNDCG@{}\tRecall@{}\tMAP@{}\tHits@{}\tPrec@{}".format(
        topk, topk, topk, topk, topk
    )
    msg += "\n{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}\t{:.4f}".format(
        avg_ndcg * 100, avg_recall * 100, avg_map * 100, avg_hit * 100, avg_prec * 100,
    )
    print(msg)
    res = {
        "ndcg": avg_ndcg * 100,
        "map": avg_map * 100,
        "recall": avg_recall * 100,
        "hit": avg_hit * 100,
        "precision": avg_prec * 100,
    }
    return msg, res
