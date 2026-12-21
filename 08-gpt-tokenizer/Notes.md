# The GPT tokenizer — what the model actually reads

[Lecture](https://youtu.be/zduSFxRajkE) · [Notebook](tokenizer.ipynb) · [Original source](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L) · [Course index](../README.md)

Ask a model to reverse a word and it may have to do something surprisingly awkward. The entire word might arrive as a single integer. Change its capitalization or put a space in front and the model may receive three completely different integers. Before studying what attention does to a prompt, look at what reaches the first embedding lookup.

The notebook is [Karpathy’s public Colab](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L). The core implementation below uses only Python. The comparisons in the notebook also use tiktoken, regex and sentencepiece.

## First inspect some real boundaries · [00:05:50](https://youtu.be/zduSFxRajkE?t=350)

Try a repeated English word, an indented Python function, Japanese text, a long integer and a string with trailing whitespace in [Tiktokenizer](https://tiktokenizer.vercel.app/). Change the encoding and keep the text fixed. Highlighted spans can include a leading space, several digits or only part of a visible character. A tokenizer is a separately trained program with a vocabulary and a deterministic segmentation policy. The language model consumes the IDs it emits.

A character vocabulary worked for Shakespeare. On the open web a new script, mathematical symbol or emoji could be absent from training. Python strings contain Unicode code points. One user-perceived character can itself contain several code points, such as a letter followed by a combining accent.

```python
s = "Aé🙂"
print([ord(c) for c in s])
print(list(s.encode("utf-8")))
print([len(s.encode(fmt)) for fmt in ("utf-8","utf-16-le","utf-32-le")])
```

ASCII covers only a small repertoire. UTF-8 preserves ASCII as single bytes and uses up to four bytes per Unicode scalar value. UTF-16 uses one or two 16-bit units, UTF-32 uses four bytes per scalar. Starting from UTF-8 gives a fixed alphabet of 256 values with no unknown ordinary byte. A raw-byte model is possible, but a long sequence costs attention work and uses up the context window. Compression buys more text per model step.

## Teach the vocabulary a new symbol · [00:23:50](https://youtu.be/zduSFxRajkE?t=1430)

Byte pair encoding begins with the byte stream. Count overlapping adjacent pairs, select the most frequent pair and replace its nonoverlapping occurrences from left to right with a new ID. Record the rule. Repeat on the shorter sequence.

For banana, the pairs an and na each occur twice. If an wins the tie, call it 256. The sequence becomes b, 256, 256, a. The next pass can merge units that already represent multiple bytes. For aaa there are two overlapping aa observations but only one replacement. That detail determines where the scan advances.

```python
from collections import Counter

def pairs(ids):
    return Counter(zip(ids, ids[1:]))

def replace(ids, pair, new):
    out = []
    i = 0
    while i < len(ids):
        if i+1 < len(ids) and (ids[i],ids[i+1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

def train_bpe(text, size):
    ids = list(text.encode("utf-8"))
    rules = {}
    vocab = {i:bytes([i]) for i in range(256)}
    for new in range(256,size):
        counts = pairs(ids)
        if not counts:
            break
        pair = max(counts, key=counts.get)
        rules[pair] = new
        vocab[new] = vocab[pair[0]] + vocab[pair[1]]
        ids = replace(ids,pair,new)
    return rules,vocab
```

This implementation resolves equal counts by first appearance. Two trainers with different tie rules can learn different vocabularies. Each new token stores the concatenated byte strings of its children. A vocabulary size of 512 allows 256 merges beyond the byte alphabet. Measure compression as original byte count divided by final token count. Evaluate on held-out text too. A corpus of repeated boilerplate can make training compression look spectacular.

## Decode bytes together, encode by rank · [00:42:47](https://youtu.be/zduSFxRajkE?t=2567)

Decoding looks up each ID, joins the resulting bytes and converts the **whole** byte string to text. Decoding pieces individually can break a multibyte character. A model can also sample arbitrary sequences that are invalid UTF-8. Replacement characters make that visible without crashing display.

Encoding is where a subtle mistake creeps in. Do not train again on the prompt. Among adjacent pairs present in the learned rules, apply the earliest learned rule first. Recompute the available pairs after a merge. Stop when no known pair remains. Here new IDs increase with merge rank, so the smallest eligible ID wins.

```python
def encode(text, rules):
    ids = list(text.encode("utf-8"))
    while len(ids) > 1:
        known = [pair for pair in pairs(ids) if pair in rules]
        if not known:
            break
        pair = min(known,key=rules.get)
        ids = replace(ids,pair,rules[pair])
    return ids

def decode(ids,vocab):
    raw = b"".join(vocab[i] for i in ids)
    return raw.decode("utf-8",errors="replace")

corpus = "banana bandana " * 100
rules,vocab = train_bpe(corpus,270)
ids = encode(corpus,rules)
print(len(corpus.encode())/len(ids))
sample = "banana 🍌 안녕"
print(encode(sample,rules))
assert decode(encode(sample,rules),vocab) == sample
```

Unseen text still works because every byte has a fallback. Save the merge order, vocabulary, preprocessing policy and special-token map together. The model learns the meaning of particular row numbers. Swapping tokenizers after training can make a perfectly good checkpoint read nonsense.

## Decide which merges are allowed · [00:57:36](https://youtu.be/zduSFxRajkE?t=3456)

Unrestricted BPE can build tokens that glue words to punctuation or absorb whole repeated phrases. GPT-style tokenizers split text with a regular expression first. Count pairs **within** each piece, pool the counts across pieces, then apply the winning merge separately inside each piece. At encoding time split with the same pattern, encode each chunk independently and concatenate the IDs.

GPT-2 separates categories such as contractions, letters, numbers, punctuation and whitespace. A leading space can travel with the following word. The later cl100k pattern handles contractions more flexibly, limits number groups to at most three digits and treats whitespace and newlines differently. This matters for indentation, numbers and the number of tokens consumed by code. The third-party regex module supports the Unicode property classes used in these patterns.

```python
import tiktoken
for name in ("gpt2","cl100k_base"):
    enc = tiktoken.get_encoding(name)
    for text in ["hello", " hello", "1234567890", "    return x", "こんにちは"]:
        ids = enc.encode_ordinary(text)
        print(name, text, ids, [enc.decode_single_token_bytes(i) for i in ids])
```

GPT-2’s original encoder maps bytes to printable Unicode stand-ins for its text-based vocabulary and merge files. They are storage conventions. GPT-2 has 256 byte entries, 50,000 merges and one end-of-text entry, giving 50,257 tokens. The minBPE exercise goes further. Reconstruct merge pairs from the learned ranks, handle the permutation of base byte IDs and compare against cl100k_base. A matching algorithm alone does not reproduce an existing vocabulary.

## Keep document boundaries explicit · [01:18:26](https://youtu.be/zduSFxRajkE?t=4706)

A document terminator is a special ID assigned outside the ordinary merge process. The literal text spelling that marker may also occur in a user’s document. Decide whether the text is data or whether the application is inserting a control symbol. With tiktoken, encode_ordinary treats the string as ordinary text. An explicit allowed_special set permits chosen markers. Keeping these paths separate prevents an accidental document boundary.

Another trap is the end of a prompt. Encoding a prefix and suffix separately can differ from encoding their concatenation because a trailing space may merge with the following word. Inspect the actual IDs at the boundary when scoring completions.

## SentencePiece makes different choices · [01:28:42](https://youtu.be/zduSFxRajkE?t=5322)

SentencePiece can train directly on raw text. Its BPE mode usually starts with Unicode characters, represents spaces with a visible marker and can fall back to bytes for characters outside its alphabet. It also supports a different unigram algorithm. The lecture explores the Llama 2 style of setup. Normalization, character coverage, dummy leading space, whitespace collapsing, byte fallback and reserved IDs all affect the result. Normalization can prevent exact recovery of the original spelling. Test tabs, repeated spaces, composed and decomposed accents and rare scripts before choosing settings.

## How big should the vocabulary be? · [01:43:27](https://youtu.be/zduSFxRajkE?t=6207)

Each extra symbol adds a row to the embedding table and a class to the prediction head. Sharing the two matrices saves parameters, though scoring more classes still costs work. Larger vocabularies shorten sequences but give rare embeddings fewer training examples. If a tokenizer saw data that the language model barely sees, an unusual token such as SolidGoldMagikarp may have a poorly trained row.

Adding a special token requires resizing the model’s vocabulary-dependent weights and training its new representation. A short learned sequence of new embeddings can also act as a compressed task prompt. In other modalities a vector quantizer can map image patches or audio features to entries in a learned codebook. The sequence model then predicts discrete IDs again.

## Revisit the strange behavior · [01:51:41](https://youtu.be/zduSFxRajkE?t=6701)

Spelling and reversal require information inside tokens. Arithmetic can involve misaligned digit groups. A language represented by more tokens per sentence gets less text into the same context. Repeated spaces once made Python indentation expensive. Structured text can consume very different budgets depending on punctuation, quotes and whitespace. Compare YAML and JSON with the actual tokenizer before choosing a format. Tokenization contributes to these effects alongside training data and model capability.

For an existing checkpoint, use its matching tokenizer. For a new model, compare compression across languages and code, round-trip behavior, special-token handling and the cost of a larger output layer. Training an end-to-end byte model remains attractive because it would let the network learn its own grouping.

## Further reading

- [minBPE exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md) walks from a basic tokenizer to matching GPT-style token IDs.
- [OpenAI GPT-2 encoder](https://github.com/openai/gpt-2/blob/master/src/encoder.py) and [tiktoken](https://github.com/openai/tiktoken) show two implementations.
- [SentencePiece](https://github.com/google/sentencepiece) documents normalization and training choices.
- [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index) separates preprocessing, training and decoding into inspectable stages.
