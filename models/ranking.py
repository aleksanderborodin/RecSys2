"""Фильтр связности, CatBoost и сбор персональных списков без доступа к тесту."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .i2i import ATTR_FEATURES, REL_FEATURES


def relevance_filter(pairs, *, seed):
    pairs = pairs.copy()
    a, b = pairs.a.to_numpy(), pairs.b.to_numpy()
    _, pair_ids = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1), axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    unique = rng.random(pair_ids.max() + 1)
    bucket = unique[pair_ids]
    pairs['rel_split'] = np.where(bucket < .60, 'fit', np.where(bucket < .80, 'valid', 'holdout'))
    fit_text = pairs[pairs.has_text & pairs.rel_split.eq('fit')]
    if fit_text.empty:
        raise ValueError('Нет текстовых пар для слабой разметки. Увеличьте подвыборку.')
    scores = ['dense', 'lexical']
    low, high = (fit_text[scores].quantile(q) for q in (.40, .70))
    positive = pairs.has_text & pairs[scores].ge(high).all(axis=1)
    negative = pairs.has_text & pairs[scores].le(low).all(axis=1) & ~positive
    pairs['weak_label'] = np.select([positive, negative], [1, 0], default=-1).astype('int8')
    fit = pairs[pairs.rel_split.eq('fit') & pairs.weak_label.ge(0)]
    valid = pairs[pairs.rel_split.eq('valid') & pairs.weak_label.ge(0)]
    if fit.weak_label.nunique() < 2 or valid.weak_label.nunique() < 2:
        raise ValueError('Слабой разметке не хватает обоих классов. Увеличьте размер выборки или пул i2i.')
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', random_state=seed))
    model.fit(fit[REL_FEATURES], fit.weak_label)
    pairs['relevance'] = model.predict_proba(pairs[REL_FEATURES])[:, 1].astype('float32')
    p, r, thresholds = precision_recall_curve(valid.weak_label, pairs.loc[valid.index, 'relevance'])
    f05 = (1.25 * p[:-1] * r[:-1]) / np.maximum(.25 * p[:-1] + r[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f05)])
    pairs['keep'] = pairs.relevance.ge(threshold)
    cutoffs = pd.DataFrame([low, high], index=['Нижний (q40)', 'Верхний (q70)'])
    return pairs, threshold, cutoffs


@dataclass(frozen=True)
class Profile:
    anchors: tuple
    seen: frozenset


def build_profiles(known, catalog, *, max_anchors, seed):
    """Для архива без времени выбираем опорные лайки по стабильному хэшу."""
    profiles = {}
    ids = {key: i for i, key in enumerate(catalog)}
    for user, group in known.groupby('user', sort=False):
        liked = group[group.rating.eq(1) & group.item.isin(ids)]
        def key(item):
            return blake2b(f'{seed}:{user}:{item}'.encode(), digest_size=8).digest(), item
        items = sorted(liked.item, key=key)
        profiles[user] = Profile(tuple(ids[i] for i in items[:max_anchors]), frozenset(group.item))
    return profiles


def pair_index(pairs):
    """Индексы строк i2i для быстрых обращений по опорному объекту."""
    return pairs.groupby('a', sort=False).indices


def rated_pairs(pairs, profiles, catalog, events):
    """Те же пары для обеих сортировок; наблюдения — только явные 0/1."""
    index = pair_index(pairs)
    candidate = pairs.b.to_numpy()
    ids = {key: i for i, key in enumerate(catalog)}
    entries = []
    for user, group in events.groupby('user', sort=False):
        if user not in profiles:
            continue
        profile = profiles[user]
        observed = {ids[item]: rating for item, rating in zip(group.item, group.rating)
                    if item in ids and item not in profile.seen}
        for a in profile.anchors:
            for row in index.get(a, ()):
                b = candidate[row]
                if b in observed:
                    entries.append((user, row, observed[b]))
    links = pd.DataFrame(entries, columns=['user', 'row', 'rating'])
    return links.join(pairs.reset_index(drop=True), on='row').drop(columns='row')


def score_attractiveness(pairs, examples, *, seed, threads):
    if examples.rating.nunique() < 2:
        raise ValueError('После фильтра в fit нужны оценки обоих классов. Увеличьте выборку или пул i2i.')
    pairs = pairs.copy()
    model = CatBoostClassifier(iterations=200, depth=5, learning_rate=.07, loss_function='Logloss',
                               l2_leaf_reg=5, verbose=False, allow_writing_files=False,
                               random_seed=seed, thread_count=threads)
    model.fit(examples[ATTR_FEATURES], examples.rating)
    pairs['attractiveness'] = model.predict_proba(pairs[ATTR_FEATURES], thread_count=threads)[:, 1].astype('float32')
    return pairs, model


def pools(pairs, profiles, catalog, limit):
    """Объединение по ID, удаление seen, общий лимит по retrieval-score (не по ранкеру)."""
    index = pair_index(pairs)
    candidate, retrieval = pairs.b.to_numpy(), pairs.retrieval.to_numpy()
    output = {}
    for user, profile in profiles.items():
        rows_by_item = defaultdict(list)
        for a in profile.anchors:
            for row in index.get(a, ()):
                b = candidate[row]
                if catalog[b] not in profile.seen:
                    rows_by_item[b].append(row)
        top = sorted(rows_by_item, key=lambda b: (-max(retrieval[rows_by_item[b]]), b))[:limit]
        output[user] = [(b, rows_by_item[b]) for b in top]
    return output


def recommend(pairs, candidate_pools, catalog, *, score, k=10):
    values = pairs[score].to_numpy()
    result = {}
    for user, pool in candidate_pools.items():
        ranked = [(b, float(max(values[rows]))) for b, rows in pool]
        result[user] = [catalog[b] for b, _ in sorted(ranked, key=lambda p: (-p[1], p[0]))[:k]]
    return result


def recommend_popular(history, profiles, catalog, k=10):
    counts = history.loc[history.rating.eq(1), 'item'].value_counts()
    items = sorted(catalog, key=lambda i: (-counts.get(i, 0), i))
    output = {}
    for user, profile in profiles.items():
        output[user] = []
        for item in items:
            if item not in profile.seen:
                output[user].append(item)
                if len(output[user]) == k:
                    break
    return output
