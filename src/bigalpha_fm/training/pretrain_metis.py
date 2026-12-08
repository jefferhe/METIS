"""Public METIS masked-reconstruction pretraining API."""

from bigalpha_fm.training.pretrain_chronoalpha import (
    ChronoAlphaPretrainTask,
    main,
)

MetisPretrainTask = ChronoAlphaPretrainTask

__all__ = ["MetisPretrainTask", "main"]
