"""Shared M5 TweedieGP shard plan (single source of truth for the runner, kernel maker and launcher)."""
N_SERIES = 30490
BLOCK = 100          # series per checkpoint file shard_<start>_<end>.npz (the sharded runner flushes every 25 series inside it)
NKERNELS = 8         # kernel k handles blocks b with b % NKERNELS == k (about 3812 series each)
OWNER = "quyenuit24"
DATASET = f"{OWNER}/m5-tweediegp-source-20261213"
DEADLINE_HOURS = 10.5


def n_blocks():
    return -(-N_SERIES // BLOCK)


def block_range(b):
    return b * BLOCK, min((b + 1) * BLOCK, N_SERIES)


def kernel_name(k, nk=NKERNELS):
    return f"m5-tweediegp-k{k}of{nk}"


def remote_slug(k, nk=NKERNELS):
    """Real Kaggle slug. k0/k1 were pushed with title "M5 TweedieGP <name>" (double-prefix slug);
    from k2 on the title equals the name, so the slug is the name itself."""
    name = kernel_name(k, nk)
    return f"m5-tweediegp-{name}" if k in (0, 1) else name


def kernel_blocks(k, nk=NKERNELS):
    return [b for b in range(n_blocks()) if b % nk == k]
