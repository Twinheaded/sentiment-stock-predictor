"""The one chronological train / validation / test splitter (P3, PHI-173).

Both pipelines use it. Samples are in time order; the split never shuffles.

    train, validation, test = chronological_split(
        n_samples, test_size=0.2, validation_size=0.1, gap=0, leftover="train")

Each part comes back as a ``range`` of sample positions.

* ``test_size`` is the fraction of all samples that goes to test (the last
  ones). ``validation_size`` is the fraction of the REST that goes to
  validation (the last of the rest).
* ``gap`` is how many samples the EARLIER part gives up at each boundary.
  The forecaster predicts several days ahead, so the last training samples'
  answers are days the next part also predicts. Dropping ``forecast days - 1``
  samples from the end of the earlier part removes that overlap. Later parts
  never move, so the test set is the same with or without a gap.
  Classification predicts one day and passes 0.
* ``leftover`` says which side gets the odd sample when ``test_size`` doesn't
  divide the samples evenly. It has no default: each pipeline must say.

  - ``"train"``: test = round down (n x test_size). Classification's rule.
  - ``"test"``:  train + validation = round down (n x (1 - test_size)).
    The forecaster's rule.

  The two pipelines rounded differently before they shared this function.
  Both rules are kept so that neither test set changes: KO stays at
  2,154 / 239 / 598, and IBM's test set stays the 185 samples that were
  fixed before any P3 number existed (PHI-173, 24 Nov 2026).
"""

LEFTOVER_RULES = ("train", "test")


def chronological_split(n_samples, *, test_size, validation_size, gap, leftover):
    """Return ``(train, validation, test)`` as ranges of sample positions."""
    if leftover not in LEFTOVER_RULES:
        raise ValueError(
            f"leftover must be one of {LEFTOVER_RULES}, got {leftover!r}")
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size!r}")
    if not 0.0 <= validation_size < 1.0:
        raise ValueError(
            f"validation_size must be at least 0 and below 1, got {validation_size!r}")
    if gap < 0:
        raise ValueError(f"gap can't be negative, got {gap!r}")

    # These two lines are each pipeline's arithmetic exactly as it was before
    # P3, so the splits come out the same to the sample.
    if leftover == "train":
        n_test = int(n_samples * test_size)
        n_train_val = n_samples - n_test
    else:
        n_train_val = int((1 - test_size) * n_samples)
        n_test = n_samples - n_train_val
    n_val = int(n_train_val * validation_size)
    n_train = n_train_val - n_val

    test = range(n_train_val, n_samples)
    if validation_size > 0:
        train = range(0, max(n_train - gap, 0))
        validation = range(n_train, max(n_train_val - gap, n_train))
    else:
        # No validation set: training sits next to test and gives up the gap.
        train = range(0, max(n_train - gap, 0))
        validation = range(n_train, n_train)

    empty = [name for name, part, needed in (
        ("train", train, True),
        ("validation", validation, validation_size > 0),
        ("test", test, True)) if needed and len(part) == 0]
    if empty:
        raise ValueError(
            f"too few samples: {n_samples} sample(s) with test_size={test_size}, "
            f"validation_size={validation_size} and gap={gap} leave nothing "
            f"for {', '.join(empty)}")
    return train, validation, test
