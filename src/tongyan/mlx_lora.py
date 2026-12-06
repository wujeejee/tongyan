"""Run `mlx_lm.lora` in a single process.

MLX aborts at start-up when the first libmpi it finds is not Open MPI (Anaconda ships MPICH). Training
here is single-device anyway, so the distributed group is replaced by a one-process stand-in.
"""

import sys

import mlx.core as mx


class _SingleProcess:
    def size(self):
        return 1

    def rank(self):
        return 0


mx.distributed.init = lambda *args, **kwargs: _SingleProcess()
mx.distributed.all_sum = lambda x, *args, **kwargs: x

from mlx_lm import lora  # noqa: E402  (must come after the patch)

if __name__ == "__main__":
    sys.argv = ["mlx_lm.lora", *sys.argv[1:]]
    lora.main()
