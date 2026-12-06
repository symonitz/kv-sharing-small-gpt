import glob
import numpy as np
import torch
def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)    # the first 1024 bytes
    assert header[0] == 20240520 and header[1] == 1, f'{path}: not a token shard'
    n = int(header[2])
    return np.memmap(path, dtype=np.uint16, mode='r', offset=1024, shape=(n,))
    """-> 1-D uint16 array of length n_tokens (from the header).
    Raise if magic != 20240520 or version != 1. Don't read the whole file into RAM."""

class Fineweb:
    def __init__(self, pattern, B, T):
        self.pattern = pattern
        self.B = B
        self.T = T
        self.names = sorted(glob.glob(pattern))
        if not self.names:
            raise FileNotFoundError(f'no files match {pattern}')
        self.shared_i = 0
        self.shared = load_shard(self.names[self.shared_i])
        self.idx_inside_shared = 0
        """pattern: glob for the shards, e.g. 'modded-nanogpt/data/fineweb10B/fineweb_train_*.bin'.
        Read them in sorted order, starting at the beginning of the first shard."""

    def load_shared_by_idx(self, idx):
        self.idx_inside_shared = 0
        self.shared_i = idx
        self.shared = load_shard(self.names[self.shared_i])

    def reset(self):
        self.load_shared_by_idx(0)
        """Back to the beginning of the first shard. The val reader calls this before every eval."""

    def next_batch(self):
        if self.idx_inside_shared + ((self.T * self.B )+ 1) > len(self.shared):
            if self.shared_i + 1 >= len(self.names):
                self.reset()
            else:
                self.load_shared_by_idx(self.shared_i + 1)

        x = self.shared[self.idx_inside_shared:self.idx_inside_shared + (self.T * self.B)]
        y = self.shared[self.idx_inside_shared + 1:self.idx_inside_shared + (self.T * self.B) + 1]
        self.idx_inside_shared += (self.T * self.B)
        x = x.reshape(self.B, self.T)
        y = y.reshape(self.B, self.T)
        x = torch.tensor(x, dtype=torch.int64)
        y = torch.tensor(y, dtype=torch.int64)
        return x, y
        """-> x, y: int64 [B, T] on the CPU; y is the stream one token ahead of x.
        No skipped or repeated tokens. Always a full batch, even across shards.
        After the last shard, start again from the first."""

if __name__ == "__main__":
    DATA = 'modded-nanogpt/data/fineweb10B'
    train_loader = Fineweb(f'{DATA}/fineweb_train_*.bin', 1, 2)
    val_loader = Fineweb(f'{DATA}/fineweb_val_*.bin', B, T)