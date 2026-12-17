"""Потоковое чтение исходного архива Дзена и разбиение без временных меток."""
import csv
import gzip
import heapq
import json
import re
from hashlib import blake2b
from html import unescape

import numpy as np
import pandas as pd


def _rows(path, *fields):
    # Словари оценок и тела статей могут превышать стандартный лимит csv.
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: отсутствуют поля CSV: {", ".join(sorted(missing))}')
        yield from reader


def _ratings(row, key):
    # Словари в оригинале содержат ID в одинарных кавычках и числовые оценки.
    values = json.loads(row[key].replace("'", '"'))
    if not isinstance(values, dict):
        raise ValueError(f'В записи пользователя нет словаря {key}')
    for item, value in values.items():
        yield item, int(value) if value in (0, 1) else None


def _users(path):
    for row in _rows(path, 'userId', 'trainRatings', 'testRatings'):
        yield row['userId'], row


def _priority(seed, user):
    return int.from_bytes(blake2b(f'{seed}:{user}'.encode(), digest_size=16).digest(), 'big')


def _frame(events):
    return pd.DataFrame(events, columns=['user', 'item', 'rating'])


def _stats(count, items, interactions):
    return {'Пользователи': count, 'Объекты': len(items), 'Взаимодействия': interactions}


def load_train(path, max_users, seed):
    """Подвыборка по стабильному хэшу ID, только среди пользователей с 0/1 в train."""
    if max_users is not None and max_users < 1:
        raise ValueError('max_users должен быть положительным или None')
    heap, seen, items, binary_items = [], set(), set(), set()
    interactions = binary = eligible = 0
    for user, row in _users(path):
        if user in seen:
            raise ValueError(f'Повторный ID пользователя: {user}')
        seen.add(user)
        rated = []
        for item, rating in _ratings(row, 'trainRatings'):
            interactions += 1
            items.add(item)
            if rating is not None:
                rated.append((user, item, rating))
                binary_items.add(item)
        if not rated:
            continue
        eligible += 1
        binary += len(rated)
        entry = (-_priority(seed, user), user, rated)
        if max_users is None or len(heap) < max_users:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    selected = {user for _, user, _ in heap}
    events = _frame(event for _, _, rated in sorted(heap, key=lambda x: x[1]) for event in rated)
    if events.empty:
        raise ValueError('В trainRatings нет оценок 0/1')
    audit = pd.DataFrame.from_dict({
        'Исходный trainRatings': _stats(len(seen), items, interactions),
        'Только оценки 0 и 1': _stats(eligible, binary_items, binary),
        'После отбора пользователей': _stats(len(selected), set(events.item), len(events)),
    }, orient='index')
    return events, selected, audit


def split_train(events, seed):
    rng = np.random.default_rng(seed)
    indices = [[], [], []]
    for _, group in events.sort_values(['user', 'item']).groupby('user', sort=False):
        ids = rng.permutation(group.index.to_numpy())
        n = len(ids)
        a = max(1, min(int(n * .60), n - 2))
        b = n if n < 3 else max(a + 1, min(int(n * .80), n - 1))
        for dst, chunk in zip(indices, (ids[:a], ids[a:b], ids[b:])):
            dst.extend(chunk)
    result = tuple(events.loc[idx] for idx in indices)
    if any(part.empty for part in result):
        raise ValueError('Разбиение пустое: увеличьте выборку.')
    return (*result, 'Внутри пользователя: seeded 60/20/20; короткие истории сначала идут в историю, затем в fit.')


def load_test(path, selected):
    events, all_items, kept_items = [], set(), set()
    count = seen = kept = kept_count = 0
    for user, row in _users(path):
        seen += 1
        keep = user in selected
        kept += keep
        for item, rating in _ratings(row, 'testRatings'):
            count += 1
            all_items.add(item)
            if keep:
                kept_items.add(item)
                kept_count += 1
                if rating is not None:
                    events.append((user, item, rating))
    result = _frame(events)
    audit = pd.DataFrame.from_dict({
        'Исходный testRatings': _stats(seen, all_items, count),
        'Те же пользователи, без изменения оценок': _stats(kept, kept_items, kept_count),
        'Оценки 0/1 для оценки': _stats(result.user.nunique(), set(result.item), len(result)),
    }, orient='index')
    return result, audit


def _text(value):
    return ' '.join(unescape(re.sub(r'<[^>]+>', ' ', value or '')).split())


def load_metadata(path, catalog):
    needed = set(catalog)
    rows = {}
    for row in _rows(path, 'itemId', 'title', 'content'):
        item = row['itemId']
        if item not in needed:
            continue
        parts = list(dict.fromkeys(filter(None, map(_text, (row['title'], row['content'])))))
        if parts:
            rows[item] = (parts[0][:150], ' '.join(parts)[:1500])
    meta = pd.DataFrame.from_dict(rows, orient='index', columns=['title', 'text']).reindex(catalog)
    if not meta.text.notna().any():
        raise ValueError('Тексты каталога не найдены. Сверьте ID и поля метаданных с DATA.md.')
    return meta.fillna('')
