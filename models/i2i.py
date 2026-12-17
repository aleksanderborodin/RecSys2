"""Готовые i2i-списки: ALS и русский контент, поиск HNSW, признаки пар."""
import re

import hnswlib
import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

E5_REPO = 'Xenova/multilingual-e5-small'
E5_REVISION = '761b726dd34fb83930e26aab4e9ac3899aa1fa78'
REL_FEATURES = ['als', 'co_like', 'co_cos', 'title_overlap', 'a_likes', 'b_likes', 'a_rate', 'b_rate']
ATTR_FEATURES = [*REL_FEATURES, 'dense', 'lexical', 'relevance']


def encode_e5(texts, threads=4, batch_size=32):
    """Квантованный multilingual-E5-small на CPU, без PyTorch и remote code."""
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def file(name):
        return hf_hub_download(E5_REPO, name, revision=E5_REVISION)

    tokenizer = Tokenizer.from_file(file('tokenizer.json'))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id('<pad>'), pad_token='<pad>')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(file('onnx/model_int8.onnx'), opts, providers=['CPUExecutionProvider'])
    keys = {i.name for i in session.get_inputs()}
    batches = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer.encode_batch(['query: ' + text for text in texts[start:start + batch_size]])
        mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {'input_ids': np.asarray([t.ids for t in tokens], dtype=np.int64), 'attention_mask': mask,
                  'token_type_ids': np.asarray([t.type_ids for t in tokens], dtype=np.int64)}
        hidden = session.run(None, {key: inputs[key] for key in keys})[0]
        pooled = np.einsum('btd,bt->bd', hidden, mask.astype('float32')) / mask.sum(1, keepdims=True)
        batches.append(normalize(pooled.astype('float32')))
    return np.vstack(batches)


def neighbors(vectors, k, seed):
    valid = np.flatnonzero(np.any(vectors != 0, axis=1))
    if len(valid) < 2:
        return {}
    index = hnswlib.Index(space='cosine', dim=vectors.shape[1])
    index.init_index(max_elements=len(valid), ef_construction=120, M=16, random_seed=seed)
    index.add_items(vectors[valid], valid, num_threads=1)
    limit = min(k + 1, len(valid))
    index.set_ef(max(100, 2 * limit))
    found, _ = index.knn_query(vectors[valid], k=limit, num_threads=1)
    return {i: [int(j) for j in ids if i != j][:k] for i, ids in zip(valid, found)}


def _text_norm(value):
    return re.sub(r'\W+', ' ', value.lower().replace('ё', 'е')).strip()


def build_lists(history, meta, *, seed=42, pool_size=60, factors=48, threads=4):
    """Кандидаты из заданного каталога: объединение ALS и E5 с RRF."""
    if pool_size < 1:
        raise ValueError('pool_size должен быть положительным')
    catalog = meta.index
    history = history[history.item.isin(catalog)]
    likes = history[history.rating.eq(1)]
    if not len(likes) or len(catalog) < 2:
        raise ValueError('Для ALS нужны лайки и как минимум два объекта истории.')
    user_ids, user_keys = pd.factorize(likes.user, sort=True)
    item_ids = catalog.get_indexer(likes.item)
    if (item_ids < 0).any():
        raise ValueError('В meta должны быть все объекты истории, включая записи без текста.')
    matrix = csr_matrix((np.ones(len(likes), dtype='float32'), (user_ids, item_ids)),
                        shape=(len(user_keys), len(catalog)))
    with threadpool_limits(limits=1, user_api='blas'):
        als = AlternatingLeastSquares(factors=factors, regularization=.10, iterations=15, alpha=20,
                                      random_state=seed, num_threads=threads)
        als.fit(matrix, show_progress=False)
    collab = normalize(als.item_factors)
    like_counts = np.asarray(matrix.sum(0)).ravel()
    collab[like_counts == 0] = 0
    counts = history.item.value_counts().reindex(catalog, fill_value=0).to_numpy()
    rates = (like_counts + 5 * history.rating.mean()) / (counts + 5)
    texts = meta.text.tolist()
    has_text = np.asarray([bool(_text_norm(t)) for t in texts])
    if has_text.sum() < 2:
        raise ValueError('Для разметки нужны тексты хотя бы двух объектов каталога.')
    dense = np.zeros((len(texts), 384), dtype='float32')
    dense[has_text] = encode_e5([t for t, ok in zip(texts, has_text) if ok], threads)
    lexical = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=100_000,
                              dtype=np.float32, preprocessor=_text_norm).fit_transform(texts).tocsr()
    als_nn = neighbors(collab, pool_size, seed)
    text_nn = neighbors(dense, pool_size, seed)
    rows = []
    for i in range(len(catalog)):
        fused = {}
        for source in (als_nn, text_nn):
            for rank, j in enumerate(source.get(i, ()), 1):
                fused[j] = fused.get(j, 0.) + 1 / (30 + rank)
        rows.extend((i, j, score) for j, score in sorted(fused.items(), key=lambda p: (-p[1], p[0]))[:pool_size])
    pairs = pd.DataFrame(rows, columns=['a', 'b', 'retrieval'])
    if pairs.empty:
        raise ValueError('Кандидаты не найдены: увеличьте подвыборку.')
    pairs[['a', 'b']] = pairs[['a', 'b']].astype('int32')
    item_users = matrix.T.tocsr()
    a, b = pairs.a.to_numpy(), pairs.b.to_numpy()
    for name, vectors in [('als', collab), ('dense', dense)]:
        pairs[name] = np.concatenate([np.einsum('ij,ij->i', vectors[a[s]], vectors[b[s]])
                                      for s in _chunks(len(a), 4096)])
    co, lex = [], []
    for s in _chunks(len(a), 512):
        i, j = a[s], b[s]
        co.append(np.asarray(item_users[i].multiply(item_users[j]).sum(1)).ravel())
        lex.append(np.asarray(lexical[i].multiply(lexical[j]).sum(1)).ravel())
    co = np.concatenate(co)
    pairs['lexical'] = np.concatenate(lex)
    pairs['has_text'] = has_text[a] & has_text[b]
    # Точный Jaccard по заголовку — отдельный признак, не TF-IDF-метка по всему тексту.
    words = [set(_text_norm(t).split()) for t in meta.title]
    pairs['title_overlap'] = np.fromiter((len(words[i] & words[j]) / max(1, len(words[i] | words[j]))
                                          for i, j in zip(a, b)), dtype='float32', count=len(a))
    pairs['co_like'] = np.log1p(co)
    pairs['co_cos'] = co / np.sqrt(np.maximum(1, like_counts[a] * like_counts[b]))
    for prefix, ids in [('a', a), ('b', b)]:
        pairs[f'{prefix}_likes'] = np.log1p(like_counts[ids])
        pairs[f'{prefix}_rate'] = rates[ids].astype('float32')
    return pairs


def _chunks(length, size):
    for start in range(0, length, size):
        yield slice(start, start + size)
