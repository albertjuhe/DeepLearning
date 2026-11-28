def compute_vocabulary(train_sents):
  vocabulary = {'<unk>':99999999}
  for sent in train_sents:
    for token in sent:
      if token in vocabulary:
        vocabulary[token] += 1
      else:
        vocabulary[token] = 1

  return vocabulary


def coverage(valid_sents, vocabulary):
    """Proportion of word occurrences in valid_sents present in the vocabulary."""
    unknown = 0
    total = 0
    for sentence in valid_sents:
        for word in sentence:
            if word not in vocabulary:
                unknown += 1
            total += 1
    return 1 - (unknown / total)

