# The GPT tokenizer — what the model actually reads

[Lecture](https://youtu.be/zduSFxRajkE) · [Notebook](tokenizer.ipynb) · [Original source](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L) · [Course index](../README.md)

Ask a model to reverse a word and it may have to do something surprisingly awkward. The entire word might arrive as a single integer. Change its capitalization or put a space in front and the model may receive three completely different integers. Before studying what attention does to a prompt, look at what reaches the first embedding lookup.

The notebook is [Karpathy’s public Colab](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L). The core implementation below uses only Python. The comparisons in the notebook also use tiktoken, regex and sentencepiece.

### Keep two training processes separate

Start from a pile of text. First train a tokenizer, or choose one that already exists. Freeze it. Encode every training document as a sequence of integers. Only then does the neural network see the data. The tokenizer can use statistics from one corpus and the language model can learn from another. A training step on the transformer changes its embeddings, attention weights and other parameters. It never changes where the tokenizer put a boundary.

For a fresh project this gives us several independent design decisions. Which units must be representable even if we have never seen them? How much of the text should fit in one model context? Which boundaries should survive compression? We’ll address these by implementing the training algorithm as well as the two functions we need after training. Install the extra packages for the later experiments with `python -m pip install regex tiktoken sentencepiece`. The standard tiktoken encodings download their data on first use.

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

### A character can have several lengths

Try two ways of writing an accented e. The first is one precomposed code point. The second uses an ordinary e followed by a combining accent. Many fonts draw the same glyph for both.

```python
import unicodedata
for text in ["é","e\u0301","안","🙂"]:
    print(repr(text),len(text),[hex(ord(c)) for c in text],list(text.encode()))
print(unicodedata.normalize("NFC","e\u0301")=="é")
```

The precomposed é takes two UTF-8 bytes. The decomposed version takes three. Converting both spellings to one canonical form may be useful in a search index. A system promising to reproduce source files byte for byte would lose information if it did that silently. This is why the normalization policy is as important as the merge list.

The smiley starts with the bytes 240,159,153,130. A byte vocabulary can represent it even if the training corpus contained no emoji. But if each byte occupied its own model position, four positions would be needed just for this single symbol. Frequent sequences deserve a shorter representation. We would also like the option to fall back to the four originals whenever we encounter a new combination.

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

### Trace the first three merges

Use a tiny input where every decision can be reconstructed by hand. In the printed sequence 97 and 98 are the ASCII bytes for a and b.

```python
stream = list(b"abababab")
for new in range(256,259):
    histogram = pairs(stream)
    winner = max(histogram,key=histogram.get)
    print("before",stream,"pair",winner,"count",histogram[winner])
    stream = replace(stream,winner,new)
    print("after ",stream)
```

The first merge turns four copies of ab into four 256s. At that point the pair (256,256) occurs at offsets zero, one and two. Only two occurrences can be replaced in the same scan. The next sequence is [257,257]. One more merge makes [258]. That last token represents all eight bytes. Its definition depends on the earlier two rules. A vocabulary entry is essentially the root of a little binary tree.

Notice what we threw away and what we kept. The merged sequence alone doesn’t tell us what 258 means. The ordered rules let us rebuild the byte string for every token in one forward pass. Each child was created before its parent, so by the time we process a rule both children already have byte representations.

BPE is greedy. It picks a locally frequent pair and commits to it. Another sequence of choices might eventually compress better. It has no notion of a word, part of speech or arithmetic digit. A pair becomes one symbol because of how often it occurs in the tokenizer’s training corpus.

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

### Why longest-match encoding gives different answers

Imagine the trainer learned bc first and ab second. Now encode abc. Both pairs are present. A left-to-right longest-match procedure might pick ab and leave c. Merge priority picks bc and leaves a. Both would decode perfectly, but the embedding lookup receives a different sequence.

```python
overlap = {(98,99):256,(97,98):257}
print(encode("abc",overlap))  # [97, 256]
for i in range(256,min(len(vocab),266)):
    print(i,repr(vocab[i]))
```

The procedure also has to revisit newly created neighbors. Suppose we learned ab and later learned the pair consisting of ab and c. The second rule cannot apply until the first creates its left child. Repeating the search ensures the longer token is discovered.

### Decode at the correct boundary

```python
raw = "🙂".encode("utf-8")
chunks = [raw[:2],raw[2:]]
print([piece.decode("utf-8",errors="replace") for piece in chunks])
print(b"".join(chunks).decode("utf-8"))
```

Both halves are valid byte strings and neither is a complete UTF-8 character. The first print has already thrown away information by converting each half to a replacement character. The second can recover the smiley. A streaming decoder needs to keep an incomplete trailing sequence until the remaining bytes arrive. For debugging a token vocabulary, inspecting bytes directly is safer than assuming every ID represents printable text.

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

### Read a pattern as a set of boundaries

The following compact pattern illustrates the older GPT-2 rules. The third-party regex library recognizes Unicode categories such as letters and numbers. An ordinary leading space can join the next run of letters. A separate alternative matches apostrophe contractions before the generic punctuation rule sees them. The alternatives are attempted from left to right.

```python
import regex
pattern = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
for sentence in ["I'm here", "I'M HERE", "x = 123456", "hello   world", "a\n\nb"]:
    print(repr(sentence),pattern.findall(sentence))
```

Read the two contractions carefully. A case-sensitive alternative handles the lowercase suffix differently from its uppercase spelling. The optional space before letters explains how a space can be bundled with world. The whitespace alternative with a negative lookahead can leave the last space for the next word. The newer cl100k rules broaden the contraction matches and limit the length of numeric runs. A split into chunks sets an **upper bound** on what can merge. A chunk of three digits may still end up as two or three tokens.

### Make the training algorithm respect these boundaries

It would be a mistake to learn a separate vocabulary for every piece. Instead, maintain one list of IDs per piece, count eligible pairs across all lists and choose a single best pair. Apply that replacement inside each list independently.

```python
def train_chunks(text,limit):
    parts = [list(piece.encode()) for piece in pattern.findall(text)]
    table = {i:bytes([i]) for i in range(256)}
    merges = {}
    for new in range(256,limit):
        counts = Counter()
        for ids in parts:
            counts.update(pairs(ids))
        if not counts:
            break
        a,b = max(counts,key=counts.get)
        merges[a,b] = new
        table[new] = table[a]+table[b]
        parts = [replace(ids,(a,b),new) for ids in parts]
    return merges,table

def encode_chunks(text,merges):
    return [i for piece in pattern.findall(text) for i in encode(piece,merges)]

training = "red 42! blue 42! red 42! " * 10
chunk_rules,chunk_vocab = train_chunks(training,290)
new_text = "red 42! blue 7!"
piece_ids = encode_chunks(new_text,chunk_rules)
print([chunk_vocab[i] for i in piece_ids])
print(decode(piece_ids,chunk_vocab))
```

The repeated phrase red 42! is common enough for unrestricted BPE to memorize it as a single entry. Here the training loop cannot observe the pair spanning the boundary between the word and the numeric chunk. It also stops early if every chunk has already become a single ID. A requested vocabulary size is a budget, not a guarantee that the training data supports that many distinct merges.

GPT-2’s original encoder maps bytes to printable Unicode stand-ins for its text-based vocabulary and merge files. They are storage conventions. GPT-2 has 256 byte entries, 50,000 merges and one end-of-text entry, giving 50,257 tokens. The minBPE exercise goes further. Reconstruct merge pairs from the learned ranks, handle the permutation of base byte IDs and compare against cl100k_base. A matching algorithm alone does not reproduce an existing vocabulary.

### Recover a learned rule from a rank table

The original GPT-2 files separate a mapping from token strings to integers from a list of ordered pairs. In tiktoken the mergeable byte strings have ranks. The minBPE exercise asks how to reconstruct which two children produced a particular parent. For the encoding used here, take its bytes and replay only the merges ranked **earlier** than the parent. Stop just before the parent itself could be formed.

```python
enc = tiktoken.get_encoding("cl100k_base")
# Private implementation data for this experiment only.
ranks = enc._mergeable_ranks

def children(token):
    ceiling = ranks[token]
    pieces = [bytes([b]) for b in token]
    while len(pieces)>2:
        options = [(ranks.get(a+b,ceiling),i)
                   for i,(a,b) in enumerate(zip(pieces,pieces[1:]))]
        rank,j = min(options)
        if rank >= ceiling:
            raise ValueError("No earlier merge")
        pieces[j:j+2] = [pieces[j]+pieces[j+1]]
    return pieces

parent = b"hello"
print(parent,ranks[parent],children(parent))
print([(i,ranks[bytes([i])]) for i in (0,32,65,255)])
```

The second print reveals the byte permutation. Our simple tokenizer assigned byte 65 to ID 65 by construction. That identity does not generally hold for a pretrained encoding. To match existing IDs, use the rank of each single-byte token as its initial ID and reverse that mapping when decoding. The regex, byte mapping, merge order and special tokens must all match. Comparing decoded text alone would miss many mistakes.

## Keep document boundaries explicit · [01:18:26](https://youtu.be/zduSFxRajkE?t=4706)

A document terminator is a special ID assigned outside the ordinary merge process. The literal text spelling that marker may also occur in a user’s document. Decide whether the text is data or whether the application is inserting a control symbol. With tiktoken, encode_ordinary treats the string as ordinary text. An explicit allowed_special set permits chosen markers. Keeping these paths separate prevents an accidental document boundary.

Another trap is the end of a prompt. Encoding a prefix and suffix separately can differ from encoding their concatenation because a trailing space may merge with the following word. Inspect the actual IDs at the boundary when scoring completions.

```python
marker = "<|endoftext|>"
ordinary = enc.encode_ordinary(marker)
special = enc.encode(marker,allowed_special={marker})
print(ordinary,special)
print(enc.decode(ordinary)==enc.decode(special))

prefix,suffix = "hello ","world"
print(enc.encode(prefix)+enc.encode(suffix))
print(enc.encode(prefix+suffix))
```

Both versions of the marker decode to the same visible characters. One is several ordinary pieces and the other has a dedicated role learned during training. A chat template might deliberately insert a boundary while a document being quoted might simply discuss it. Preserve that distinction when constructing a sequence.

The two ways of joining hello and world demonstrate a different boundary issue. The first encoding ends with a standalone space. In the joint version it can be absorbed by world. If you want to measure the likelihood of an answer after a prompt, inspect where the answer begins **after** tokenization. Otherwise the slice you score may include the wrong piece.

## SentencePiece makes different choices · [01:28:42](https://youtu.be/zduSFxRajkE?t=5322)

SentencePiece can train directly on raw text. Its BPE mode usually starts with Unicode characters, represents spaces with a visible marker and can fall back to bytes for characters outside its alphabet. It also supports a different unigram algorithm. The lecture explores the Llama 2 style of setup. Normalization, character coverage, dummy leading space, whitespace collapsing, byte fallback and reserved IDs all affect the result. Normalization can prevent exact recovery of the original spelling. Test tabs, repeated spaces, composed and decomposed accents and rare scripts before choosing settings.

### A small SentencePiece experiment

Train on a tiny multilingual sample and deliberately leave emoji out. The vocabulary must reserve room for all 256 byte fallbacks, the unknown symbol and the alphabet. We’ll use an in-memory model so you can repeat the experiment without overwriting files.

```python
import io
import sentencepiece as spm
buffer = io.BytesIO()
lines = ["hello world", "hello again", "안녕하세요", "hello   again"]*20
spm.SentencePieceTrainer.train(
    sentence_iterator=iter(lines),model_writer=buffer,model_type="bpe",
    vocab_size=300,hard_vocab_limit=False,byte_fallback=True,
    normalization_rule_name="identity",remove_extra_whitespaces=False,
    add_dummy_prefix=False,character_coverage=1.0,bos_id=-1,eos_id=-1,
    minloglevel=2
)
sp = spm.SentencePieceProcessor(model_proto=buffer.getvalue())
for text in ["hello   again","hello 🙂","안녕하세요"]:
    codes = sp.encode(text,out_type=int)
    print([sp.id_to_piece(i) for i in codes],repr(sp.decode(codes)))
```

A visible lower block marker in the pieces represents whitespace. The unseen smiley should travel through byte pieces. With byte fallback disabled an unseen symbol may collapse to an unknown entry. Such an entry can tell a model that something unusual occurred but cannot tell a decoder exactly what disappeared. A dummy prefix, when enabled, makes the beginning of a sentence resemble a word preceded by whitespace. These choices affect IDs even if you leave the learned merges alone.

## How big should the vocabulary be? · [01:43:27](https://youtu.be/zduSFxRajkE?t=6207)

Each extra symbol adds a row to the embedding table and a class to the prediction head. Sharing the two matrices saves parameters, though scoring more classes still costs work. Larger vocabularies shorten sequences but give rare embeddings fewer training examples. If a tokenizer saw data that the language model barely sees, an unusual token such as SolidGoldMagikarp may have a poorly trained row.

Adding a special token requires resizing the model’s vocabulary-dependent weights and training its new representation. A short learned sequence of new embeddings can also act as a compressed task prompt. In other modalities a vector quantizer can map image patches or audio features to entries in a learned codebook. The sequence model then predicts discrete IDs again.

### Count the trade in parameters and positions

Take a model with width 768. Another 10,000 tokens require 7,680,000 additional embedding values. A separate readout of the same width costs that much again. At generation time the model also has to score a larger set of alternatives. On the other side of the trade, compressing a passage from 1,000 tokens to 800 reduces the number of entries in a dense attention matrix from a million to 640,000 per head. Other work scales roughly linearly with token count. Which vocabulary wins depends on what text you process and where the computation is spent.

For a new control symbol, reserve an unused ID, extend the embedding and output tables consistently, and expose the model to examples showing what that ID does. If a long repeated instruction is represented by one new symbol, the model must learn how to interpret that new embedding. Merely shortening the sequence and assigning a number does not transfer knowledge of the original instruction.

The same distinction matters for other modalities. A learned image encoder might map small regions into vectors and choose the closest entry in a finite codebook. A sequence model can predict those entries, and a decoder can reconstruct an image. Unlike the byte-pair examples, such quantization may discard detail. The interface of discrete IDs is shared even though the representation and reconstruction guarantees differ.

## Revisit the strange behavior · [01:51:41](https://youtu.be/zduSFxRajkE?t=6701)

Spelling and reversal require information inside tokens. Arithmetic can involve misaligned digit groups. A language represented by more tokens per sentence gets less text into the same context. Repeated spaces once made Python indentation expensive. Structured text can consume very different budgets depending on punctuation, quotes and whitespace. Compare YAML and JSON with the actual tokenizer before choosing a format. Tokenization contributes to these effects alongside training data and model capability.

For an existing checkpoint, use its matching tokenizer. For a new model, compare compression across languages and code, round-trip behavior, special-token handling and the cost of a larger output layer. Training an end-to-end byte model remains attractive because it would let the network learn its own grouping.

### Measure a real prompt instead of estimating by eye

```python
examples = [
    'name: Ada\nskills:\n  - math\n  - code',
    '{"name":"Ada","skills":["math","code"]}',
    'def twice(x):\n    return x + x\n',
    '12345678901234567890',
    '東京で会いましょう',
]
for text in examples:
    sizes = [len(tiktoken.get_encoding(key).encode_ordinary(text))
             for key in ("gpt2","cl100k_base")]
    print(len(text.encode()),sizes,repr(text))
```

Read the first number as UTF-8 bytes and the next two as token counts. The same code sample can become cheaper simply because a later vocabulary represents indentation efficiently. A shorter character string can also require more tokens. To choose a tokenizer for a multilingual application, repeat the experiment on matched content from each language rather than treating English tokens per word as a universal conversion factor.

## Further reading

- [minBPE exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md) walks from a basic tokenizer to matching GPT-style token IDs.
- [OpenAI GPT-2 encoder](https://github.com/openai/gpt-2/blob/master/src/encoder.py) and [tiktoken](https://github.com/openai/tiktoken) show two implementations.
- [SentencePiece](https://github.com/google/sentencepiece) documents normalization and training choices.
- [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index) separates preprocessing, training and decoding into inspectable stages.
