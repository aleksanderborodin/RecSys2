"""Проверки и метрики: знаменатель задают целевые объекты, а не выдача."""
import numpy as np
import pandas as pd


def targets(events, profiles, catalog):
    universe = set(catalog)
    positives = events[events.rating.eq(1)].groupby('user', sort=False).item.agg(set).to_dict()
    result = {}
    audit = {'Пользователи с оценками 0/1': events.user.nunique(),
             'Без положительных оценок': events.user.nunique() - len(positives),
             'Без опорного лайка': 0, 'Без допустимых целей после фильтра': 0,
             'Пользователи в метрике': 0, 'Все положительные цели': sum(map(len, positives.values())),
             'Цели у пользователей без опорного лайка': 0, 'Цели вне каталога': 0,
             'Цели уже в истории': 0, 'Допустимые цели': 0}
    for user, items in positives.items():
        profile = profiles.get(user)
        if profile is None or not profile.anchors:
            audit['Без опорного лайка'] += 1
            audit['Цели у пользователей без опорного лайка'] += len(items)
            continue
        audit['Цели вне каталога'] += len(items - universe)
        known = items & universe
        audit['Цели уже в истории'] += len(known & profile.seen)
        eligible = known - profile.seen
        if eligible:
            result[user] = eligible
            audit['Допустимые цели'] += len(eligible)
        else:
            audit['Без допустимых целей после фильтра'] += 1
    audit['Пользователи в метрике'] = len(result)
    return result, pd.Series(audit, name='Количество')


def topk_metrics(recommendations, truth, k=10):
    recall, ndcg, lengths = [], [], []
    discount = 1 / np.log2(np.arange(2, k + 2))
    for user, positives in truth.items():
        ranked = list(dict.fromkeys(recommendations.get(user, ())))[:k]
        hits = np.asarray([item in positives for item in ranked], dtype=float)
        recall.append(hits.sum() / len(positives))
        ndcg.append(hits @ discount[:len(hits)] / discount[:min(k, len(positives))].sum())
        lengths.append(len(ranked))
    return {f'NDCG@{k}': _mean(ndcg), f'Recall@{k}': _mean(recall),
            'Средняя длина выдачи': _mean(lengths), 'Пользователи': len(truth)}


def _mean(values):
    return float(np.mean(values)) if len(values) else np.nan


def relevance_report(before, after, before_pools, after_pools, truth, catalog, *, limit):
    rows = []
    for i2i, pools in [(before, before_pools), (after, after_pools)]:
        labeled = i2i[i2i.rel_split.eq('holdout') & i2i.weak_label.ge(0)]
        recalls = [len({catalog[b] for b, _ in pools.get(user, ())} & items) / len(items)
                   for user, items in truth.items()]
        rows.append({'Связанные среди размеченных': labeled.weak_label.mean(),
                     'Размеченные holdout-пары': len(labeled),
                     'Средняя длина списка i2i': len(i2i) / len(catalog),
                     'Средний размер пула пользователя': _mean([len(pools.get(u, ())) for u in truth]),
                     f'Recall@{limit} кандидатов': _mean(recalls)})
    return pd.DataFrame(rows, index=['До фильтра', 'После фильтра'])


def grouped_ndcg(examples, k=10):
    scores = {'Релевантность': [], 'Аттрактивность': []}
    discount = 1 / np.log2(np.arange(2, k + 2))
    total = positives = 0
    for _, group in examples.groupby(['user', 'a'], sort=False):
        total += 1
        n_positive = int(group.rating.sum())
        positives += n_positive > 0
        if group.rating.nunique() < 2:
            continue  # Без обоих классов порядок не различим. Одинаково для обеих моделей.
        ideal = discount[:min(k, n_positive)].sum()
        for label, score in [('Релевантность', 'relevance'), ('Аттрактивность', 'attractiveness')]:
            ranked = group.sort_values([score, 'b'], ascending=[False, True]).rating.to_numpy()[:k]
            scores[label].append(ranked @ discount[:len(ranked)] / ideal)
    return pd.DataFrame.from_dict({name: {f'NDCG@{k}': _mean(values), 'Группы в метрике': len(values),
                                         'Группы без положительных': total - positives,
                                         'Группы только с положительными': positives - len(values)}
                                   for name, values in scores.items()}, orient='index')


def list_example(examples, meta):
    cols = ['Материал', 'Оценка', 'Место по связи', 'Место по интересу']
    for (user, a), group in examples.groupby(['user', 'a'], sort=False):
        if len(group) < 3 or group.rating.nunique() < 2:
            continue
        rel = group.sort_values(['relevance', 'b'], ascending=[False, True]).b.tolist()
        attr = group.sort_values(['attractiveness', 'b'], ascending=[False, True]).b.tolist()
        if rel != attr:
            positions = {b: i for i, b in enumerate(rel, 1)}
            ratings = group.set_index('b').rating.to_dict()
            title = meta.title.iloc[a] or f'ID {meta.index[a]}'
            return title, pd.DataFrame([(meta.title.iloc[b] or f'ID {meta.index[b]}', ratings[b], positions[b], rank)
                                        for rank, b in enumerate(attr[:10], 1)], columns=cols)
    return None, pd.DataFrame(columns=cols)


def rejected_examples(pairs, meta):
    # Сначала пограничные примеры обоих классов слабой разметки: видны ошибки фильтра.
    dropped = pairs[pairs.rel_split.eq('holdout') & pairs.weak_label.ge(0) & ~pairs.keep]
    chosen = (dropped.sort_values(['relevance', 'a', 'b'], ascending=[False, True, True])
              .groupby('weak_label').head(3))
    return pd.DataFrame({'Опорный материал': meta.title.iloc[chosen.a].to_numpy(),
                         'Кандидат': meta.title.iloc[chosen.b].to_numpy(),
                         'Слабая метка (1 = связь)': chosen.weak_label.to_numpy(),
                         'Оценка связи': chosen.relevance.to_numpy()})
